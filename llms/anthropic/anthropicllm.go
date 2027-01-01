package anthropic

import (
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/vxcontrol/langchaingo/callbacks"
	"github.com/vxcontrol/langchaingo/httputil"
	"github.com/vxcontrol/langchaingo/internal/answer"
	"github.com/vxcontrol/langchaingo/internal/modelinfo"
	"github.com/vxcontrol/langchaingo/internal/toolcall"
	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/anthropic/internal/anthropicclient"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
	"github.com/vxcontrol/langchaingo/llms/structuredoutput"
)

const providerAnthropic = "anthropic"

var (
	ErrEmptyResponse            = errors.New("no response")
	ErrMissingToken             = errors.New("missing the Anthropic API key, set it in the ANTHROPIC_API_KEY environment variable")
	ErrUnexpectedResponseLength = errors.New("unexpected length of response")
	ErrInvalidContentType       = errors.New("invalid content type")
	ErrUnsupportedMessageType   = errors.New("unsupported message type")
	ErrUnsupportedContentType   = errors.New("unsupported content type")
	ErrEmptySystemMessage       = errors.New("system message has no parts")
)

// ErrModelRefusal is the shared refusal error, aliased for callers of this door.
type ErrModelRefusal = llms.ErrModelRefusal

const (
	RoleUser      = "user"
	RoleAssistant = "assistant"
	RoleSystem    = "system"
)

type LLM struct {
	CallbacksHandler     callbacks.Handler
	client               *anthropicclient.Client
	defaultCacheStrategy *CacheStrategy
	models               *modelinfo.Cache[reasoning.ClaudeReport]
}

var _ llms.Model = (*LLM)(nil)

// New returns a new Anthropic LLM.
func New(opts ...Option) (*LLM, error) {
	options := &options{
		token:      os.Getenv(tokenEnvVarName),
		baseURL:    anthropicclient.DefaultBaseURL,
		httpClient: httputil.DefaultClient,
	}

	for _, opt := range opts {
		opt(options)
	}

	c, err := newClientFromOptions(options)
	if err != nil {
		return nil, fmt.Errorf("anthropic: failed to create client: %w", err)
	}

	llm := &LLM{
		client:               c,
		defaultCacheStrategy: options.defaultCacheStrategy,
	}
	if !options.noModelLookup {
		llm.models = modelinfo.New[reasoning.ClaudeReport](modelinfo.DefaultTTL)
	}
	return llm, nil
}

func newClientFromOptions(options *options) (*anthropicclient.Client, error) {
	if options.federation == nil && len(options.token) == 0 {
		return nil, ErrMissingToken
	}

	clientOptions := []anthropicclient.Option{
		anthropicclient.WithHTTPClient(options.httpClient),
		anthropicclient.WithLegacyTextCompletionsAPI(options.useLegacyTextCompletionsAPI),
		anthropicclient.WithAnthropicBetaHeader(options.anthropicBetaHeader),
	}
	if options.federation != nil {
		clientOptions = append(clientOptions, anthropicclient.WithFederation(*options.federation))
	}

	return anthropicclient.New(options.token, options.model, options.baseURL, clientOptions...)
}

// Call requests a completion for the given prompt.
func (o *LLM) Call(ctx context.Context, prompt string, options ...llms.CallOption) (string, error) {
	return llms.GenerateFromSinglePrompt(ctx, o, prompt, options...)
}

// GenerateContent implements the Model interface.
func (o *LLM) GenerateContent(ctx context.Context, messages []llms.MessageContent, options ...llms.CallOption) (resp *llms.ContentResponse, err error) { //nolint:lll,nonamedreturns
	// Emit exactly one closing callback: HandleLLMError on any error (transport,
	// config or a structured-output validation failure), otherwise
	// HandleLLMGenerateContentEnd — consistent across every provider adapter. For a
	// structured-output validation failure resp is non-nil (the assembled response
	// is returned alongside the typed error); it is nil for a hard error.
	if o.CallbacksHandler != nil {
		o.CallbacksHandler.HandleLLMGenerateContentStart(ctx, messages)
		defer func() {
			if err != nil {
				o.CallbacksHandler.HandleLLMError(ctx, err)
			} else {
				o.CallbacksHandler.HandleLLMGenerateContentEnd(ctx, resp)
			}
		}()
	}

	opts := &llms.CallOptions{}
	for _, opt := range options {
		opt(opts)
	}

	if o.client.UseLegacyTextCompletionsAPI {
		return generateCompletionsContent(ctx, o, messages, opts)
	}

	return generateMessagesContent(ctx, o, messages, opts)
}

func generateCompletionsContent(ctx context.Context, o *LLM, messages []llms.MessageContent, opts *llms.CallOptions) (*llms.ContentResponse, error) { //nolint:lll
	if err := opts.ValidateReasoning(); err != nil {
		return nil, err
	}
	if len(messages) == 0 || len(messages[0].Parts) == 0 {
		return nil, ErrEmptyResponse
	}

	msg0 := messages[0]
	part := msg0.Parts[0]
	partText, ok := part.(llms.TextContent)
	if !ok {
		return nil, fmt.Errorf("anthropic: unexpected message type: %T", part)
	}
	prompt := fmt.Sprintf("\n\nHuman: %s\n\nAssistant:", partText.Text)
	result, err := o.client.CreateCompletion(ctx, &anthropicclient.CompletionRequest{
		Model:         opts.GetModel(),
		Prompt:        prompt,
		MaxTokens:     opts.GetMaxTokens(),
		StopWords:     opts.GetStopWords(),
		Temperature:   opts.GetTemperature(),
		TopP:          opts.GetTopP(),
		StreamingFunc: opts.StreamingFunc,
	})
	if err != nil {
		// The closing callback is emitted once by GenerateContent's deferred handler.
		return nil, fmt.Errorf("anthropic: failed to create completion: %w", err)
	}

	warn := &llms.Warnings{}
	completionsModel := o.client.EffectiveModel(opts.GetModel())
	reportAnthropicCompletions(warn, completionsModel, *opts)
	reportAnthropicCompletionsMessages(warn, completionsModel, messages)

	resp := &llms.ContentResponse{
		Choices: []*llms.ContentChoice{
			{
				Content:    result.Text,
				StopReason: result.StopReason,
				Truncated:  llms.IsTruncated(result.StopReason),
			},
		},
		Warnings: warn.List(),
	}
	if err := llms.CheckTruncation(resp, *opts); err != nil {
		return resp, err
	}
	return resp, nil
}

func generateMessagesContent(ctx context.Context, o *LLM, messages []llms.MessageContent, opts *llms.CallOptions) (*llms.ContentResponse, error) { //nolint:lll,funlen,cyclop
	if err := opts.ValidateReasoning(); err != nil {
		return nil, err
	}
	if err := llms.CheckToolCalls(messages); err != nil {
		return nil, err
	}

	// Resolve through the same chain the request uses (per-call, then client, then
	// package default), so the capability resolver classifies the exact model the
	// API will run — otherwise an unset model reads as unknown while the wire runs
	// the default (an adaptive-only model that rejects budget thinking and sampling).
	model := o.client.EffectiveModel(opts.GetModel())
	rules := &claudeRules{model: model, lookup: func() reasoning.ClaudeReport { return o.claudeReport(ctx, model) }}

	chatMessages, origins, systemPrompt, err := processMessages(messages, model)
	if err != nil {
		return nil, fmt.Errorf("anthropic: failed to process messages: %w", err)
	}
	warn := &llms.Warnings{}
	toolsSent, err := warn.ToolsWithAFunction(model, opts.Tools)
	if err != nil {
		return nil, err
	}
	opts.Tools = toolsSent

	var thinking *anthropicclient.ThinkingPayload
	var outputConfig *anthropicclient.OutputConfig
	switch opts.Reasoning.ResolveMode() { //nolint:exhaustive // ReasoningDefault leaves thinking unset (the default)
	case llms.ReasoningOn:
		// The wire mechanism is resolved from the model, not the raw Adaptive
		// flag: adaptive-only generations reject budget thinking and vice versa,
		// so honor the caller's preference only where the model accepts it.
		effort := string(opts.Reasoning.GetEffort(opts.GetMaxTokens()))
		if !rules.thinks() {
			break
		}
		adaptive := rules.adaptive(opts.Reasoning.Adaptive)
		budget := rules.clampBudget(opts.Reasoning.GetTokens(opts.GetMaxTokens()))
		if !adaptive && budget <= 0 {
			refusal := &reasoning.ErrEffortHasNoBudget{Model: model, Effort: effort}
			if rules.keepRefusal(warn, "WithReasoning", effort, rules.clampEffort(effort), refusal) {
				return nil, refusal
			}
			adaptive = true
		}
		if adaptive {
			thinking = &anthropicclient.ThinkingPayload{
				Type:    "adaptive",
				Display: "summarized",
			}
			if !opts.Reasoning.DelegatesDepth() {
				if sent := rules.effort(effort, warn); sent != "" {
					outputConfig = &anthropicclient.OutputConfig{Effort: sent}
				}
			}
		} else {
			thinking = &anthropicclient.ThinkingPayload{
				Type:   "enabled",
				Budget: budget,
			}
			// Some budget-thinking models (Opus 4.5) also honor effort; without this
			// the caller's effort is silently dropped on the budget path.
			if rules.effortWithBudget() {
				outputConfig = &anthropicclient.OutputConfig{Effort: rules.clampEffort(effort)}
			}
		}
	case llms.ReasoningOff:
		off, err := rules.off(warn)
		if err != nil {
			return nil, err
		}
		switch off { //nolint:exhaustive // only Claude-relevant wires are handled; others are a no-op
		case reasoning.OffDisableClaude:
			thinking = &anthropicclient.ThinkingPayload{Type: "disabled"}
		case reasoning.OffBetweenToolsClaude:
			thinking = &anthropicclient.ThinkingPayload{Type: "between_tools"}
		}
	}

	if thinking != nil && thinking.Type == "enabled" && llms.ForcesToolUse(opts.ToolChoice) && len(opts.Tools) > 0 {
		return nil, &ErrForcedToolUseWithThinking{Model: model}
	}
	onTheWire := *opts
	onTheWire.Functions, onTheWire.ExtraBody = nil, nil
	if err := llms.CheckForcedToolUse(model, onTheWire, warn); err != nil {
		return nil, err
	}

	endsOnAssistant := len(chatMessages) > 0 && chatMessages[len(chatMessages)-1].Role == RoleAssistant
	if err := llms.CheckClaudePrefill(model, endsOnAssistant); err != nil {
		return nil, err
	}

	// Structured output rides in output_config.format, merged with any effort set
	// above (the two are independent). The schema constrains the final text only.
	if outputConfig, err = applyAnthropicStructuredOutput(opts, rules, endsOnAssistant, outputConfig, warn); err != nil {
		return nil, err
	}

	tools := toolsToTools(opts.Tools)
	if len(tools) == 0 {
		warn.AddToolChoiceWithoutTools(model, opts.ToolChoice)
	}

	switch opts.CacheLayout {
	case llms.CacheLayoutNone:
	case llms.CacheLayoutGrowing:
		warn.AddDroppedCacheMarkers(model, dropCacheMarkers(systemPrompt, chatMessages))
		placeGrowingCacheMarkers(tools, &systemPrompt, chatMessages)
	default:
		if strategy := cacheStrategyFor(o.defaultCacheStrategy, opts); strategy != nil {
			applyCacheStrategy(&tools, &systemPrompt, &chatMessages, *strategy)
		}
	}

	betaHeaders := extractBetaHeaders(opts, thinking)

	// Convert system prompt to appropriate type
	system := systemPrompt
	if systemPrompt != nil {
		switch sp := systemPrompt.(type) {
		case string:
			if sp == "" {
				system = nil
			} else {
				system = sp
			}
		case []anthropicclient.Content:
			if len(sp) == 0 {
				system = nil
			} else {
				system = sp
			}
		}
	}

	temperature, topP, topK, maxTokens := opts.Temperature, opts.TopP, opts.TopK, opts.GetMaxTokens()
	switch {
	case thinking != nil && thinking.Type == "adaptive":
		if topP == nil || !reasoning.ClaudeKeepsTopPWhileThinking(model, *topP) {
			topP = nil
		}
		temperature = nil
		topK = nil
	case thinking != nil && thinking.Type == "enabled" && thinking.Budget > 0:
		keepTopP := topP != nil && opts.Temperature == nil &&
			reasoning.ClaudeKeepsTopPWhileThinking(model, *topP)
		switch {
		case reasoning.ClaudeRejectsSampling(model), keepTopP:
			temperature = nil
		default:
			temperature = getFloatPointer(1.0)
		}
		if !keepTopP {
			topP = nil
		}
		topK = nil
		if !slices.Contains(betaHeaders, anthropicInterleavedThinkingBeta) ||
			!reasoning.ClaudeInterleavesOnBudget(model) {
			maxTokens = reasoning.ClaudeMaxTokensForBudget(thinking.Budget, maxTokens)
		}
	case reasoning.ClaudeRejectsSampling(model):
		// Adaptive-only models reject sampling params even without thinking.
		temperature = nil
		topP = nil
		topK = nil
	case reasoning.ClaudeMutuallyExclusiveSampling(model) && temperature != nil && topP != nil:
		topP = nil
	}

	reportAnthropicSampling(warn, model, *opts, thinking, outputConfig, temperature, topP, topK, maxTokens)
	temperature = warn.ClampClaudeTemperature(model, temperature)

	rules.addInherited(warn)
	result, err := o.client.CreateMessage(ctx, &anthropicclient.MessageRequest{
		Model:         opts.GetModel(),
		Messages:      chatMessages,
		System:        system,
		MaxTokens:     &maxTokens,
		StopWords:     opts.StopWords,
		Temperature:   temperature,
		TopP:          topP,
		TopK:          topK,
		Speed:         opts.InferenceSpeed,
		Tools:         tools,
		ToolChoice:    anthropicToolChoiceWith(tools, opts.ToolChoice),
		Thinking:      thinking,
		OutputConfig:  outputConfig,
		BetaHeaders:   betaHeaders,
		StreamingFunc: opts.StreamingFunc,
	})
	if err != nil {
		// The closing callback is emitted once by GenerateContent's deferred handler.
		wrapped := fmt.Errorf("anthropic: failed to create message: %w", vendorRefusal(err, origins))
		if result == nil {
			return nil, warn.Explain(wrapped)
		}
		result.DropUnfinishedToolUses()
		if result.StopReason == "" {
			warn.AddUsageLost(model, "the stream ended before the count of its output tokens")
		}
		partial, buildErr := processAnthropicResponse(result, model, warn)
		if buildErr != nil {
			return nil, warn.Explain(wrapped)
		}
		if truncated := llms.CheckTruncation(partial, *opts); truncated != nil {
			return partial, errors.Join(wrapped, truncated)
		}
		return partial, wrapped
	}
	response, err := processAnthropicResponse(result, model, warn)
	if err != nil {
		return response, err
	}
	if err := llms.CheckTruncation(response, *opts); err != nil {
		return response, err
	}
	// When structured output was requested, validate the final text against the
	// original schema. The response is returned alongside the typed error so the
	// caller keeps usage and diagnostics.
	if err := validateAnthropicStructuredOutput(opts, model, result, response); err != nil {
		return response, err
	}
	return response, nil
}

// anthropicTextContent concatenates the text of every text block in a response.
func anthropicTextContent(contents []anthropicclient.Content) string {
	var b strings.Builder
	for _, c := range contents {
		if tc, ok := c.(*anthropicclient.TextContent); ok {
			b.WriteString(tc.Text)
		}
	}
	return b.String()
}

func lastAnthropicText(contents []anthropicclient.Content) string {
	for _, c := range slices.Backward(contents) {
		if tc, ok := c.(*anthropicclient.TextContent); ok && tc.Text != "" {
			return tc.Text
		}
	}
	return ""
}

var errSchemaMissed = errors.New("the model ended the answer without matching the schema")

func anthropicRefusal(result *anthropicclient.MessageResponsePayload) *ErrModelRefusal {
	refusal := &ErrModelRefusal{
		Provider:                 "anthropic",
		Message:                  anthropicTextContent(result.Content),
		InputTokens:              result.Usage.InputTokens,
		OutputTokens:             result.Usage.OutputTokens,
		CacheCreationInputTokens: result.Usage.CacheCreationInputTokens,
		CacheReadInputTokens:     result.Usage.CacheReadInputTokens,
	}
	if result.StopDetails != nil {
		refusal.Category = result.StopDetails.Category
		refusal.Explanation = result.StopDetails.Explanation
	}
	return refusal
}

// processAnthropicResponse converts Anthropic API response to standard ContentResponse
func processAnthropicResponse(
	result *anthropicclient.MessageResponsePayload, model string, warn *llms.Warnings,
) (*llms.ContentResponse, error) {
	if result == nil {
		return nil, ErrEmptyResponse
	}
	if len(result.Content) == 0 && result.StopReason == "" {
		return nil, ErrEmptyResponse
	}

	var thoughts reasoning.Collector
	var toolCalls []llms.ToolCall
	var textContent strings.Builder
	var parts answer.Parts

	for _, content := range result.Content {
		switch cv := content.(type) {
		case *anthropicclient.ThinkingContent:
			thoughts.Thought(cv.Thinking, []byte(cv.Signature))
		case *anthropicclient.RedactedThinkingContent:
			thoughts.Encrypted([]byte(cv.Data))
		case *anthropicclient.TextContent:
			textContent.WriteString(cv.Text)
			parts.Text(cv.Text)
			if cv.Text != "" {
				thoughts.Text()
			}
		case *anthropicclient.ToolUseContent:
			arguments, err := cv.Arguments()
			if err != nil {
				return nil, fmt.Errorf("anthropic: failed to marshal tool use arguments: %w", err)
			}
			toolCall := llms.ToolCall{
				ID:   cv.ID,
				Type: "function",
				FunctionCall: &llms.FunctionCall{
					Name:      cv.Name,
					Arguments: toolcall.Normalize(arguments),
				},
			}
			toolCalls = append(toolCalls, toolCall)
			parts.ToolCall(toolCall)
			thoughts.ToolCall()
		}
	}
	contentReasoning := thoughts.Reasoning().WrittenBy(model)

	// Build response choice - reasoning ALWAYS goes to choice, not tool calls
	choice := &llms.ContentChoice{
		Content:    textContent.String(),
		Reasoning:  contentReasoning, // Always in choice for Anthropic
		ToolCalls:  toolCalls,
		Parts:      parts.With(contentReasoning),
		StopReason: result.StopReason,
		Truncated:  llms.IsTruncated(result.StopReason),
		GenerationInfo: map[string]any{
			// Standardized field names for cross-provider compatibility
			"PromptTokens":             result.Usage.InputTokens + result.Usage.CacheCreationInputTokens + result.Usage.CacheReadInputTokens,
			"CompletionTokens":         result.Usage.OutputTokens,
			"TotalTokens":              result.Usage.InputTokens + result.Usage.CacheCreationInputTokens + result.Usage.CacheReadInputTokens + result.Usage.OutputTokens,
			"ReasoningTokens":          result.Usage.OutputTokensDetails.ThinkingTokens,
			"PromptCachedTokens":       result.Usage.CacheReadInputTokens,
			"CacheReadInputTokens":     result.Usage.CacheReadInputTokens,
			"CacheCreationInputTokens": result.Usage.CacheCreationInputTokens,
			// Special fields for Anthropic cache creation
			"CacheCreationEphemeral5mInputTokens": result.Usage.CacheCreation.Ephemeral5mInputTokens,
			"CacheCreationEphemeral1hInputTokens": result.Usage.CacheCreation.Ephemeral1hInputTokens,
			"InferenceSpeed":                      result.Usage.Speed,
			// Special fields for Anthropic
			"InputTokens":  result.Usage.InputTokens,
			"OutputTokens": result.Usage.OutputTokens,
			"ServiceTier":  result.Usage.ServiceTier,
		},
	}

	response := &llms.ContentResponse{Choices: []*llms.ContentChoice{choice}, Warnings: warn.List()}
	if result.StopReason == "refusal" {
		return response, anthropicRefusal(result)
	}
	if unknown := unreadableAnswer(result.Content); unknown != "" {
		return response, fmt.Errorf("%w: the answer holds nothing but %s", ErrUnsupportedContentType, unknown)
	}
	return response, nil
}

func unreadableAnswer(blocks []anthropicclient.Content) string {
	var kinds []string
	for _, block := range blocks {
		if _, unknown := block.(*anthropicclient.UnknownContent); !unknown {
			return ""
		}
		kinds = append(kinds, cmp.Or(block.GetType(), "a block without a type"))
	}
	return strings.Join(kinds, ", ")
}

func toolsToTools(tools []llms.Tool) []anthropicclient.Tool {
	toolReq := make([]anthropicclient.Tool, len(tools))
	for i, tool := range tools {
		toolReq[i] = anthropicclient.Tool{
			Name:        tool.Function.Name,
			Description: tool.Function.Description,
			InputSchema: toolcall.Schema(tool.Function.Parameters),
		}
	}
	return toolReq
}

func imageSource(url string) (anthropicclient.ImageSource, error) {
	if hasPrefixFold(url, "https://") || hasPrefixFold(url, "http://") {
		return anthropicclient.ImageSource{Type: "url", URL: url}, nil
	}
	if data, mediaType, err := parseBase64URI(url); err == nil {
		return anthropicclient.ImageSource{Type: "base64", MediaType: mediaType, Data: data}, nil
	}
	return anthropicclient.ImageSource{}, fmt.Errorf("%w: image URL is neither base64 data nor http(s)",
		ErrUnsupportedContentType)
}

func hasPrefixFold(s, prefix string) bool {
	return len(s) >= len(prefix) && strings.EqualFold(s[:len(prefix)], prefix)
}

// parseBase64URI returns values data, media type from a base64 URI and error if invalid.
func parseBase64URI(uri string) (string, string, error) {
	re := regexp.MustCompile(`^data:(.*?);base64,(.*)$`)
	matches := re.FindStringSubmatch(uri)
	if len(matches) != 3 {
		return "", "", errors.New("invalid base64 URI")
	}

	return matches[2], matches[1], nil
}

func cacheStrategyFor(clientStrategy *CacheStrategy, opts *llms.CallOptions) *CacheStrategy {
	if strategy, ok := opts.Metadata["anthropic:cache_strategy"].(CacheStrategy); ok {
		return &strategy
	}
	return clientStrategy
}

// convertCacheControl converts shared llms.CacheControl to Anthropic-specific format
func convertCacheControl(llmCache *llms.CacheControl) *anthropicclient.CacheControl {
	if llmCache == nil {
		return nil
	}

	anthropicCache := &anthropicclient.CacheControl{
		Type: llmCache.Type,
	}

	// Convert duration to TTL string
	if llmCache.Duration > 0 {
		if llmCache.Duration >= time.Hour {
			anthropicCache.TTL = "1h"
		} else {
			anthropicCache.TTL = "5m" // Default
		}
	}

	return anthropicCache
}

// applyCacheStrategy applies automatic cache control based on strategy.
// Anthropic cache hierarchy: tools → system → messages
// Each breakpoint caches the entire prefix up to that point.
func applyCacheStrategy(
	tools *[]anthropicclient.Tool,
	systemPrompt *any,
	chatMessages *[]anthropicclient.ChatMessage,
	strategy CacheStrategy,
) {
	// Determine TTL
	ttl := strategy.TTL
	if ttl == "" {
		ttl = "5m" // Default to 5-minute cache
	}

	cacheControl := &anthropicclient.CacheControl{
		Type: "ephemeral",
		TTL:  ttl,
	}

	// 1. Cache tools (if requested and tools exist)
	if strategy.CacheTools && tools != nil && len(*tools) > 0 {
		// Per Anthropic docs: mark the LAST tool in the array
		(*tools)[len(*tools)-1].CacheControl = cacheControl
	}

	// 2. Cache system (if requested and system exists)
	if strategy.CacheSystem && systemPrompt != nil {
		switch sp := (*systemPrompt).(type) {
		case []anthropicclient.Content:
			// System is in array format - mark last content block
			if len(sp) > 0 {
				markLastContentBlockForCaching(sp, cacheControl)
				*systemPrompt = sp
			}
		case string:
			// System is a string - convert to array format to add cache control
			if sp != "" {
				systemBlocks := []anthropicclient.Content{
					&anthropicclient.TextContent{
						Type:         "text",
						Text:         sp,
						CacheControl: cacheControl,
					},
				}
				*systemPrompt = systemBlocks
			}
		}
	}

	// 3. Cache messages (if requested and messages exist)
	if strategy.CacheMessages && chatMessages != nil && len(*chatMessages) > 0 {
		// Per Anthropic docs: mark the LAST content block of the LAST message
		// This creates a cache breakpoint that includes ALL conversation history up to this point:
		// - First turn: caches the initial prompt
		// - Subsequent turns: caches prompt + all previous assistant responses + tool results
		// This enables incremental caching where each turn reads the previous cache + writes new content
		lastMessage := &(*chatMessages)[len(*chatMessages)-1]
		if len(lastMessage.Content) > 0 {
			markLastContentBlockForCaching(lastMessage.Content, cacheControl)
		}
	}
}

// markLastContentBlockForCaching marks the last content block with cache control.
func markLastContentBlockForCaching(contents []anthropicclient.Content, cacheControl *anthropicclient.CacheControl) {
	if len(contents) == 0 {
		return
	}

	lastIdx := len(contents) - 1
	switch c := contents[lastIdx].(type) {
	case *anthropicclient.TextContent:
		// Only set if not already set (explicit cache control takes precedence)
		if c.CacheControl == nil {
			c.CacheControl = cacheControl
		}
	case *anthropicclient.ToolResultContent:
		if c.CacheControl == nil {
			c.CacheControl = cacheControl
		}
	case *anthropicclient.ImageContent:
		if c.CacheControl == nil {
			c.CacheControl = cacheControl
		}
	case *anthropicclient.ToolUseContent:
		if c.CacheControl == nil {
			c.CacheControl = cacheControl
		}
	}
}

// processMessages also returns, for each message it renders, the index in
// messages of the message it came from.
func processMessages(messages []llms.MessageContent, target string) ([]anthropicclient.ChatMessage, []int, any, error) {
	chatMessages := make([]anthropicclient.ChatMessage, 0, len(messages))
	origins := make([]int, 0, len(messages))
	var systemBlocks []anthropicclient.Content
	leftOutAfter := -1

	for i, msg := range messages {
		var chatMessage anthropicclient.ChatMessage
		var err error
		switch msg.Role {
		case llms.ChatMessageTypeSystem:
			var blocks []anthropicclient.Content
			if blocks, err = systemTextBlocks(msg); err != nil {
				return nil, nil, "", err
			}
			systemBlocks = append(systemBlocks, blocks...)
			continue
		case llms.ChatMessageTypeHuman:
			if chatMessage, err = handleHumanMessage(msg); err != nil {
				return nil, nil, "", fmt.Errorf("anthropic: failed to handle human message: %w", err)
			}
		case llms.ChatMessageTypeAI:
			if chatMessage, err = handleAIMessage(msg, target); err != nil {
				return nil, nil, "", fmt.Errorf("anthropic: failed to handle AI message: %w", err)
			}
			if saysNothing(chatMessage.Content) {
				leftOutAfter = len(chatMessages) - 1
				continue
			}
		case llms.ChatMessageTypeTool:
			if chatMessage, err = handleToolMessage(msg); err != nil {
				return nil, nil, "", fmt.Errorf("anthropic: failed to handle tool message: %w", err)
			}
			if last := len(origins) - 1; last >= 0 && messages[origins[last]].Role == llms.ChatMessageTypeTool {
				joinToolResults(&chatMessages[last], chatMessage)
				continue
			}
		case llms.ChatMessageTypeGeneric, llms.ChatMessageTypeFunction:
			return nil, nil, "", fmt.Errorf("anthropic: %w: %v", ErrUnsupportedMessageType, msg.Role)
		default:
			return nil, nil, "", fmt.Errorf("anthropic: %w: %v", ErrUnsupportedMessageType, msg.Role)
		}
		if last := len(chatMessages) - 1; last >= 0 && last == leftOutAfter && chatMessages[last].Role == chatMessage.Role {
			chatMessages[last].Content = append(chatMessages[last].Content, chatMessage.Content...)
			continue
		}
		chatMessages = append(chatMessages, chatMessage)
		origins = append(origins, i)
	}

	return chatMessages, origins, systemParam(systemBlocks), nil
}

func systemParam(blocks []anthropicclient.Content) any {
	switch len(blocks) {
	case 0:
		return ""
	case 1:
		if text, ok := blocks[0].(*anthropicclient.TextContent); ok && text.CacheControl == nil {
			return text.Text
		}
	}
	return blocks
}

func systemTextBlocks(msg llms.MessageContent) ([]anthropicclient.Content, error) {
	if len(msg.Parts) == 0 {
		return nil, fmt.Errorf("anthropic: %w", ErrEmptySystemMessage)
	}
	blocks := make([]anthropicclient.Content, 0, len(msg.Parts))
	for _, part := range msg.Parts {
		var cacheControl *anthropicclient.CacheControl
		if cached, ok := part.(CachedContent); ok {
			part, cacheControl = cached.ContentPart, convertCacheControl(cached.CacheControl)
		}
		text, ok := part.(llms.TextContent)
		if !ok {
			return nil, fmt.Errorf("anthropic: %w for system message", ErrInvalidContentType)
		}
		if text.Text == "" && cacheControl == nil {
			continue
		}
		blocks = append(blocks, &anthropicclient.TextContent{Type: "text", Text: text.Text, CacheControl: cacheControl})
	}
	return blocks, nil
}

func handleHumanMessage(msg llms.MessageContent) (anthropicclient.ChatMessage, error) {
	var contents []anthropicclient.Content

	for _, part := range msg.Parts {
		switch p := part.(type) {
		case CachedContent:
			// Handle cached content with cache control
			cacheControl := convertCacheControl(p.CacheControl)

			// Process the wrapped content
			switch wrapped := p.ContentPart.(type) {
			case llms.TextContent:
				contents = append(contents, &anthropicclient.TextContent{
					Type:         "text",
					Text:         wrapped.Text,
					CacheControl: cacheControl,
				})
			case llms.BinaryContent:
				contents = append(contents, &anthropicclient.ImageContent{
					Type: "image",
					Source: anthropicclient.ImageSource{
						Type:      "base64",
						MediaType: wrapped.MIMEType,
						Data:      base64.StdEncoding.EncodeToString(wrapped.Data),
					},
					CacheControl: cacheControl,
				})
			default:
				return anthropicclient.ChatMessage{}, fmt.Errorf("anthropic: unsupported cached content part type: %T", wrapped)
			}
		case llms.TextContent:
			contents = append(contents, &anthropicclient.TextContent{
				Type: "text",
				Text: p.Text,
			})
		case llms.BinaryContent:
			contents = append(contents, &anthropicclient.ImageContent{
				Type: "image",
				Source: anthropicclient.ImageSource{
					Type:      "base64",
					MediaType: p.MIMEType,
					Data:      base64.StdEncoding.EncodeToString(p.Data),
				},
			})
		case llms.ImageURLContent:
			source, err := imageSource(p.URL)
			if err != nil {
				return anthropicclient.ChatMessage{}, fmt.Errorf("anthropic: %w for human message", err)
			}
			contents = append(contents, &anthropicclient.ImageContent{Type: "image", Source: source})
		default:
			return anthropicclient.ChatMessage{}, fmt.Errorf("anthropic: unsupported human message part type: %T", part)
		}
	}

	if len(contents) == 0 {
		return anthropicclient.ChatMessage{}, fmt.Errorf("anthropic: no valid content in human message")
	}

	return anthropicclient.ChatMessage{
		Role:    RoleUser,
		Content: contents,
	}, nil
}

func handleAIMessage(msg llms.MessageContent, target string) (anthropicclient.ChatMessage, error) {
	var thoughts []reasoning.Block
	for _, part := range msg.Parts {
		if p, ok := part.(llms.TextContent); ok {
			thoughts = append(thoughts, replayedReasoning(p.Reasoning, target).Sequence()...)
		}
	}
	placed := reasoning.Place(thoughts)

	message := anthropicclient.ChatMessage{
		Role:    RoleAssistant,
		Content: []anthropicclient.Content{},
	}

	for _, part := range msg.Parts {
		switch p := part.(type) {
		case llms.TextContent:
			if p.Text != "" {
				message.Content = append(message.Content, thinkingContents(placed.BeforeText())...)
				message.Content = append(message.Content, &anthropicclient.TextContent{Type: "text", Text: p.Text})
			}
		case llms.ToolCall:
			var inputStruct map[string]interface{}
			dec := json.NewDecoder(strings.NewReader(toolcall.Normalize(p.FunctionCall.Arguments)))
			dec.UseNumber()
			if err := dec.Decode(&inputStruct); err != nil {
				return anthropicclient.ChatMessage{}, fmt.Errorf("anthropic: tool call %q: %w: %s", p.ID,
					toolcall.ErrNotAnObject, err.Error())
			}
			if _, err := dec.Token(); !errors.Is(err, io.EOF) {
				return anthropicclient.ChatMessage{}, fmt.Errorf("anthropic: %w: data follows the object: %s",
					toolcall.ErrNotAnObject, p.FunctionCall.Arguments)
			}

			toolUse := &anthropicclient.ToolUseContent{
				Type:  "tool_use",
				ID:    toolcall.SpelledID(p.ID),
				Name:  p.FunctionCall.Name,
				Input: inputStruct,
			}
			message.Content = append(message.Content, thinkingContents(placed.BeforeToolCall())...)
			message.Content = append(message.Content, toolUse)
		default:
			return anthropicclient.ChatMessage{}, fmt.Errorf("anthropic: %w for AI message", ErrInvalidContentType)
		}
	}
	message.Content = append(message.Content, thinkingContents(placed.Rest())...)

	return message, nil
}

func saysNothing(contents []anthropicclient.Content) bool {
	return !slices.ContainsFunc(contents, func(content anthropicclient.Content) bool {
		text, ok := content.(*anthropicclient.TextContent)
		return !ok || strings.TrimSpace(text.Text) != ""
	})
}

func replayedReasoning(r *reasoning.ContentReasoning, target string) *reasoning.ContentReasoning {
	if reasoning.IsClaude(target) {
		return reasoning.ForClaude(r, target)
	}
	return r
}

func thinkingContents(blocks []reasoning.Block) []anthropicclient.Content {
	contents := []anthropicclient.Content{}
	for _, block := range blocks {
		if block.Redacted != nil {
			contents = append(contents, &anthropicclient.RedactedThinkingContent{
				Type: anthropicclient.EventTypeRedactedThinking,
				Data: string(block.Redacted),
			})
			continue
		}
		thinking := &anthropicclient.ThinkingContent{Type: "thinking", Thinking: block.Text}
		if len(block.Signature) > 0 {
			thinking.Signature = string(block.Signature)
		}
		contents = append(contents, thinking)
	}
	return contents
}

type ToolResult struct {
	Type      string `json:"type"`
	ToolUseID string `json:"tool_use_id"`
	Content   string `json:"content"`
}

func handleToolMessage(msg llms.MessageContent) (anthropicclient.ChatMessage, error) {
	results := make([]anthropicclient.Content, 0, len(msg.Parts))
	var texts []anthropicclient.Content
	for _, part := range msg.Parts {
		switch p := part.(type) {
		case llms.ToolCallResponse:
			results = append(results, &anthropicclient.ToolResultContent{
				Type:      "tool_result",
				ToolUseID: toolcall.SpelledID(p.ToolCallID),
				Content:   p.Content,
			})
		case llms.TextContent:
			texts = append(texts, &anthropicclient.TextContent{Type: "text", Text: p.Text})
		default:
			return anthropicclient.ChatMessage{}, fmt.Errorf("anthropic: %w for tool message", ErrInvalidContentType)
		}
	}
	if len(results) == 0 {
		return anthropicclient.ChatMessage{}, fmt.Errorf("anthropic: %w for tool message", ErrInvalidContentType)
	}
	return anthropicclient.ChatMessage{Role: RoleUser, Content: append(results, texts...)}, nil
}

// joinToolResults keeps the results of one turn in one user message, ahead of any
// text: Claude stops calling tools in parallel when the history splits them.
func joinToolResults(turn *anthropicclient.ChatMessage, next anthropicclient.ChatMessage) {
	turn.Content = append(turn.Content, next.Content...)
	slices.SortStableFunc(turn.Content, func(a, b anthropicclient.Content) int {
		return cmp.Compare(textAfterResults(a), textAfterResults(b))
	})
}

func textAfterResults(part anthropicclient.Content) int {
	if _, isResult := part.(*anthropicclient.ToolResultContent); isResult {
		return 0
	}
	return 1
}

const (
	anthropicFastModeBeta            = "fast-mode-2026-02-01"
	anthropicInterleavedThinkingBeta = "interleaved-thinking-2025-05-14"
)

// extractBetaHeaders extracts beta headers from call options. thinking is the
// mechanism actually resolved for this request (nil when no thinking), so the
// interleaved-thinking beta keys off the real wire shape rather than the caller's
// raw Adaptive flag, which the model-aware resolver may have overridden.
func extractBetaHeaders(opts *llms.CallOptions, thinking *anthropicclient.ThinkingPayload) []string {
	// Extract beta headers for prompt caching support
	var betaHeaders []string
	if opts.Metadata != nil {
		if headers, ok := opts.Metadata["anthropic:beta_headers"].([]string); ok {
			// Filter out empty headers
			for _, h := range headers {
				if h != "" {
					betaHeaders = append(betaHeaders, h)
				}
			}
		}
	}

	// Budget thinking + tools needs the interleaved-thinking beta; adaptive
	// thinking interleaves natively and needs no header.
	if thinking != nil && thinking.Type == "enabled" && len(opts.Tools) > 0 {
		betaHeaders = appendIfMissing(betaHeaders, anthropicInterleavedThinkingBeta)
	}

	if opts.InferenceSpeed != nil {
		betaHeaders = appendIfMissing(betaHeaders, anthropicFastModeBeta)
	}

	return betaHeaders
}

var schemaLimits = structuredoutput.Limits{Vendor: "Anthropic", OptionalProperties: 24, UnionTypedProperties: 16}

// applyAnthropicStructuredOutput folds a per-call structured-output schema into
// output_config.format, preserving any effort already set on cfg. It rejects a
// known-unsupported model and message prefilling (a trailing assistant message)
// with typed errors before the request is sent.
func applyAnthropicStructuredOutput(
	opts *llms.CallOptions,
	rules *claudeRules,
	endsOnAssistant bool,
	cfg *anthropicclient.OutputConfig,
	warn *llms.Warnings,
) (*anthropicclient.OutputConfig, error) {
	so := opts.StructuredOutput
	if so == nil {
		return cfg, nil
	}
	if err := opts.ValidateStructuredOutput(); err != nil {
		return nil, err
	}
	model := rules.model
	if !rules.structuredOutput() {
		refusal := &llms.ErrStructuredOutputUnsupported{
			Provider: providerAnthropic,
			Model:    model,
			Reason:   "model predates the output_config.format JSON Schema mode",
		}
		asked := cmp.Or(so.Name, "a JSON Schema")
		if rules.keepRefusal(warn, "WithStructuredOutput", asked, asked, refusal) {
			return nil, refusal
		}
	}
	if endsOnAssistant {
		return nil, &llms.ErrStructuredOutputConflict{
			Provider: providerAnthropic,
			Detail:   "structured output is incompatible with assistant message prefilling",
		}
	}
	// Anthropic rejects an object schema that omits additionalProperties:false;
	// turn that documented, locally-detectable requirement into a typed error.
	if err := structuredoutput.RequireClosedObjects(so.Schema); err != nil {
		return nil, err
	}
	if reasoning.IsClaude(model) && reasoning.ClaudeGrammarHoldsSchema(model) {
		if err := structuredoutput.RequireWithinLimits(so.Schema, schemaLimits); err != nil {
			return nil, err
		}
	}
	if cfg == nil {
		cfg = &anthropicclient.OutputConfig{}
	}
	cfg.Format = &anthropicclient.OutputFormat{
		Type:   "json_schema",
		Schema: so.Schema,
	}
	return cfg, nil
}

// validateAnthropicStructuredOutput validates the final text against the original
// schema, but only for a normal-final turn: a tool_use, max_tokens or refusal turn is
// intermediate or aborted. The answer may legitimately span several text blocks, except
// on a model no grammar holds to the schema, where only the last block is the answer.
func validateAnthropicStructuredOutput(
	opts *llms.CallOptions,
	model string,
	result *anthropicclient.MessageResponsePayload,
	resp *llms.ContentResponse,
) error {
	so := opts.StructuredOutput
	if so == nil {
		return nil
	}
	switch result.StopReason {
	case "end_turn", "stop_sequence":
	case "schema_enforcement_failed":
		return &llms.ErrStructuredOutputValidation{
			Provider: providerAnthropic, Model: model, StopReason: result.StopReason, Cause: errSchemaMissed,
		}
	default:
		return nil
	}
	text := anthropicTextContent(result.Content)
	if !reasoning.ClaudeGrammarHoldsSchema(model) {
		text = lastAnthropicText(result.Content)
	}
	if len(resp.Choices) > 0 {
		resp.Choices[0].Content = text
	}
	return structuredoutput.Validate(so.Schema, providerAnthropic, model, 0, result.StopReason, text)
}

// appendIfMissing appends val to slice if not already present
func appendIfMissing(slice []string, val string) []string {
	for _, item := range slice {
		if item == val {
			return slice // Already present
		}
	}
	return append(slice, val)
}

func getFloatPointer(f float64) *float64 {
	return &f
}

func anthropicToolChoiceWith(tools []anthropicclient.Tool, choice any) any {
	if len(tools) == 0 {
		return nil
	}
	return anthropicToolChoice(choice)
}

func anthropicToolChoice(choice any) any {
	oneCall := llms.DisablesParallelToolUse(choice)
	switch kind, name := llms.ClassifyToolChoice(choice); kind {
	case llms.ToolChoiceNamed:
		return anthropicclient.ToolChoice{Type: "tool", Name: name, DisableParallelToolUse: oneCall}
	case llms.ToolChoiceAny:
		return anthropicclient.ToolChoice{Type: "any", DisableParallelToolUse: oneCall}
	case llms.ToolChoiceAuto:
		return anthropicclient.ToolChoice{Type: "auto", DisableParallelToolUse: oneCall}
	case llms.ToolChoiceNone:
		return anthropicclient.ToolChoice{Type: "none"}
	default:
		return choice
	}
}
