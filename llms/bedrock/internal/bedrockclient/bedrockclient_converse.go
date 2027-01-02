package bedrockclient

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/vxcontrol/langchaingo/internal/answer"
	"github.com/vxcontrol/langchaingo/internal/numutil"
	"github.com/vxcontrol/langchaingo/internal/toolcall"
	"github.com/vxcontrol/langchaingo/internal/vendorerr"
	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
	"github.com/vxcontrol/langchaingo/llms/streaming"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/document"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
	"github.com/aws/smithy-go"
)

// ConverseClient wraps the Bedrock Converse API client
type ConverseClient struct {
	client BedrockRuntimeClientInterface
}

// BedrockRuntimeClientInterface defines the interface for bedrock runtime operations
type BedrockRuntimeClientInterface interface {
	Converse(ctx context.Context, input *bedrockruntime.ConverseInput, optFns ...func(*bedrockruntime.Options)) (*bedrockruntime.ConverseOutput, error)
	ConverseStream(ctx context.Context, input *bedrockruntime.ConverseStreamInput, optFns ...func(*bedrockruntime.Options)) (*bedrockruntime.ConverseStreamOutput, error)
}

// NewConverseClient creates a new Converse API client
func NewConverseClient(client BedrockRuntimeClientInterface) *ConverseClient {
	return &ConverseClient{
		client: converseReadOnlyBodies{client},
	}
}

// CreateCompletionConverse creates a completion using the Converse API
func (c *ConverseClient) CreateCompletionConverse(ctx context.Context, input *ConverseInput) (*llms.ContentResponse, error) {
	warn := &llms.Warnings{}
	warn.AddInherited(input.ModelID)
	input.Warnings = warn
	converseInput, origins, err := c.buildConverseInput(input)
	if err != nil {
		return nil, fmt.Errorf("failed to build converse input: %w", err)
	}

	reportConverseInput(warn, input, converseInput)

	streamed := input.StreamingFunc != nil
	if streamed && converseInput.ToolConfig != nil && reasoning.BedrockTakesToolsOnlyUnstreamed(input.ModelID) {
		streamed = false
		warn.Add(llms.Warning{
			Kind: llms.WarningSubstitute, Option: "WithStreamingFunc", Model: input.ModelID,
			Asked: "a stream", Sent: "a whole answer",
			Reason: "Amazon Bedrock takes tools for this model only without a stream",
		})
	}
	var resp *llms.ContentResponse
	if streamed {
		resp, err = c.handleStreamingResponse(ctx, converseInput, input.StreamingFunc, warn)
	} else if resp, err = c.handleNonStreamingResponse(ctx, converseInput); err == nil {
		err = callWithWholeAnswer(ctx, input.StreamingFunc, resp)
	}
	if resp == nil {
		return nil, warn.Explain(vendorRefusal(err, origins))
	}
	resp.Warnings = warn.List()
	if err != nil {
		return resp, vendorRefusal(err, origins)
	}
	if err := validateConverseStructuredOutput(input, resp); err != nil {
		return resp, err
	}
	return resp, nil
}

// ConverseInput represents input for the Converse API
type ConverseInput struct {
	Messages         []Message
	ModelID          string
	MaxTokens        *int
	Temperature      *float64
	TopP             *float64
	TopK             *int
	StopSequences    []string
	Tools            []llms.Tool
	ToolChoice       any
	StreamingFunc    streaming.Callback
	ReasoningConfig  *llms.ReasoningConfig
	EnableCaching    bool
	CacheLayout      llms.CacheLayout
	StructuredOutput *llms.StructuredOutputConfig
	Warnings         *llms.Warnings
}

type converseThinkingPayload struct {
	Type         string `json:"type" document:"type"`
	BudgetTokens int    `json:"budget_tokens,omitempty" document:"budget_tokens,omitempty"`
	// Display keeps adaptive reasoning text visible ("summarized"); Opus 4.7+
	// otherwise omits it by default.
	Display string `json:"display,omitempty" document:"display,omitempty"`
}

// converseOutputConfig carries the adaptive-thinking effort. It is a sibling of
// "thinking" inside additionalModelRequestFields.
type converseOutputConfig struct {
	Effort string `json:"effort,omitempty" document:"effort,omitempty"`
}

type converseAdditionalModelRequestFields struct {
	Thinking     *converseThinkingPayload `json:"thinking,omitempty" document:"thinking,omitempty"`
	OutputConfig *converseOutputConfig    `json:"output_config,omitempty" document:"output_config,omitempty"`
	TopK         *int                     `json:"top_k,omitempty" document:"top_k,omitempty"`
}

type converseNovaReasoningConfig struct {
	Type               string `json:"type" document:"type"`
	MaxReasoningEffort string `json:"maxReasoningEffort,omitempty" document:"maxReasoningEffort,omitempty"`
}

type converseNovaInferenceConfig struct {
	TopK *int `json:"topK,omitempty" document:"topK,omitempty"`
}

type converseNovaFields struct {
	ReasoningConfig *converseNovaReasoningConfig `json:"reasoningConfig,omitempty" document:"reasoningConfig,omitempty"`
	InferenceConfig *converseNovaInferenceConfig `json:"inferenceConfig,omitempty" document:"inferenceConfig,omitempty"`
}

type converseGrokReasoning struct {
	Effort string `json:"effort,omitempty" document:"effort,omitempty"`
}

type converseGrokFields struct {
	Reasoning *converseGrokReasoning `json:"reasoning,omitempty" document:"reasoning,omitempty"`
}

type converseGptOssFields struct {
	ReasoningEffort string `json:"reasoning_effort" document:"reasoning_effort"`
}

// buildConverseInput converts our input to AWS Converse format
func (c *ConverseClient) buildConverseInput(input *ConverseInput) (*bedrockruntime.ConverseInput, []int, error) {
	messages := input.Messages
	switch {
	case reasoning.BedrockRejectsReasoningReplay(input.ModelID):
		messages = withoutReasoning(messages)
	case reasoning.IsClaude(input.ModelID):
		messages = withReasoning(messages, input.ModelID, reasoning.ForClaude)
	default:
		messages = withReasoning(messages, input.ModelID, reasoning.ForConverse)
	}
	converseMessages, origins, systemPrompts, err := c.convertMessages(messages)
	if err != nil {
		return nil, nil, fmt.Errorf("failed to convert messages: %w", err)
	}
	last := len(converseMessages) - 1
	if err := llms.CheckClaudePrefill(input.ModelID, last >= 0 && converseMessages[last].Role == types.ConversationRoleAssistant); err != nil {
		return nil, nil, err
	}

	// Build inference configuration
	inferenceConfig := &types.InferenceConfiguration{}
	if input.MaxTokens != nil && *input.MaxTokens > 0 {
		maxTokens := *input.MaxTokens
		if ceiling := answerCeiling(input.ModelID); ceiling != 0 && GetProvider(input.ModelID) == "nova" {
			maxTokens = min(maxTokens, ceiling)
		}
		inferenceConfig.MaxTokens = aws.Int32(numutil.SaturateInt32(maxTokens))
	}
	if input.Temperature != nil {
		temperature := unitRange(clampTemperature(input.ModelID, *input.Temperature))
		inferenceConfig.Temperature = aws.Float32(float32(temperature))
	}
	if input.TopP != nil {
		topP := unitRange(reasoning.NovaClampTopP(input.ModelID, *input.TopP))
		inferenceConfig.TopP = aws.Float32(float32(topP))
	}
	if stops := converseStopSequences(input.StopSequences); len(stops) > 0 {
		inferenceConfig.StopSequences = stops
	}

	switch {
	case input.CacheLayout == llms.CacheLayoutGrowing:
		input.Warnings.AddDroppedCacheMarkers(input.ModelID, dropCachePoints(&systemPrompts, converseMessages))
		placeGrowingCachePoints(&systemPrompts, converseMessages, !reasoning.BedrockCachesFiveMinutesOnly(input.ModelID))
	case input.EnableCaching && len(converseMessages) > 0:
		c.addCachePointToMessages(converseMessages)
	}

	converseInput := &bedrockruntime.ConverseInput{
		ModelId:         aws.String(input.ModelID),
		Messages:        converseMessages,
		InferenceConfig: inferenceConfig,
	}
	if reasoning.BedrockExplainsRefusals(input.ModelID) {
		converseInput.AdditionalModelResponseFieldPaths = []string{"/stop_details"}
	}

	// Add system prompts if any
	if len(systemPrompts) > 0 {
		// Add cachePoint after system if caching is enabled
		if input.EnableCaching {
			systemPrompts = append(systemPrompts, &types.SystemContentBlockMemberCachePoint{
				Value: types.CachePointBlock{
					Type: types.CachePointTypeDefault,
					Ttl:  types.CacheTTLFiveMinutes,
				},
			})
		}
		converseInput.System = systemPrompts
	}

	kind, toolName := llms.ClassifyToolChoice(input.ToolChoice)
	if kind == llms.ToolChoiceNamed && len(input.Tools) > 0 && !converseTakesNamedToolChoice(input.ModelID) {
		return nil, nil, &reasoning.ErrForcedToolChoiceUnsupported{Model: input.ModelID, Choice: toolName}
	}
	if len(input.Tools) > 0 && (kind != llms.ToolChoiceNone || carriesToolBlocks(converseMessages)) {
		toolConfig, err := c.convertToolsToToolConfig(input.Tools, input.ToolChoice)
		if err != nil {
			return nil, nil, fmt.Errorf("failed to convert tools: %w", err)
		}
		converseInput.ToolConfig = toolConfig
	}

	// Add additional model fields
	additionalModelFields := converseAdditionalModelRequestFields{}
	var familyFields any
	novaClearsSampling := false
	switch input.ReasoningConfig.ResolveMode() {
	case llms.ReasoningOn:
		maxTokens := 0 // Use 0 to let it use default maxTokens
		if input.MaxTokens != nil {
			maxTokens = *input.MaxTokens
		}
		setAdaptive := func() {
			additionalModelFields.Thinking = &converseThinkingPayload{Type: "adaptive", Display: "summarized"}
			if !input.ReasoningConfig.DelegatesDepth() {
				effort := reasoning.ClaudeClampEffort(input.ModelID, string(input.ReasoningConfig.GetEffort(maxTokens)), reasoning.ProviderBedrock)
				additionalModelFields.OutputConfig = &converseOutputConfig{Effort: effort}
			}
			// Adaptive models reject sampling params.
			inferenceConfig.Temperature = nil
			inferenceConfig.TopP = nil
		}
		setBudget := func() error {
			tokens := reasoning.ClaudeClampBudget(input.ModelID, input.ReasoningConfig.GetTokens(maxTokens))
			if tokens <= 0 {
				return &reasoning.ErrEffortHasNoBudget{
					Model:  input.ModelID,
					Effort: string(input.ReasoningConfig.GetEffort(maxTokens)),
				}
			}
			additionalModelFields.Thinking = &converseThinkingPayload{Type: "enabled", BudgetTokens: tokens}
			if reasoning.ClaudeSupportsEffortWithBudget(input.ModelID, reasoning.ProviderBedrock) {
				effort := reasoning.ClaudeClampEffort(input.ModelID, string(input.ReasoningConfig.GetEffort(maxTokens)), reasoning.ProviderBedrock)
				additionalModelFields.OutputConfig = &converseOutputConfig{Effort: effort}
			}
			if isAnthropicModelID(input.ModelID) {
				inferenceConfig.Temperature = aws.Float32(1.0)
				inferenceConfig.TopP = nil
			}
			return nil
		}
		setNova := func() {
			if input.ReasoningConfig.DelegatesDepth() {
				familyFields = converseNovaFields{
					ReasoningConfig: &converseNovaReasoningConfig{
						Type: "enabled", MaxReasoningEffort: reasoning.NovaDelegatedEffort,
					},
				}
				return
			}
			effort := reasoning.NovaEffort(string(input.ReasoningConfig.GetEffort(maxTokens)))
			familyFields = converseNovaFields{
				ReasoningConfig: &converseNovaReasoningConfig{Type: "enabled", MaxReasoningEffort: effort},
			}
			if reasoning.NovaClearsInferenceConfigAt(effort) {
				inferenceConfig.MaxTokens = nil
				inferenceConfig.Temperature = nil
				inferenceConfig.TopP = nil
				novaClearsSampling = true
			}
		}
		setGrok := func() {
			if input.ReasoningConfig.DelegatesDepth() {
				familyFields = converseGrokFields{Reasoning: &converseGrokReasoning{}}
				return
			}
			effort := reasoning.GrokEffort(input.ModelID, string(input.ReasoningConfig.GetEffort(maxTokens)))
			familyFields = converseGrokFields{Reasoning: &converseGrokReasoning{Effort: effort}}
		}
		setGptOss := func() {
			if input.ReasoningConfig.DelegatesDepth() {
				return
			}
			if effort := reasoning.GptOssEffort(string(input.ReasoningConfig.GetEffort(maxTokens))); effort != "" {
				familyFields = converseGptOssFields{ReasoningEffort: effort}
			}
		}
		setGLM := func() {
			if input.ReasoningConfig.DelegatesDepth() {
				return
			}
			effort := reasoning.BedrockGLMEffort(input.ModelID, string(input.ReasoningConfig.GetEffort(maxTokens)))
			familyFields = converseGptOssFields{ReasoningEffort: effort}
		}
		switch reasoning.ResolveMechanism(input.ModelID, input.ReasoningConfig.Adaptive,
			isAnthropicModelID(input.ModelID), c.supportsReasoning(input.ModelID)) {
		case reasoning.MechanismAdaptive:
			setAdaptive()
		case reasoning.MechanismBudget:
			if err := setBudget(); err != nil {
				var noBudget *reasoning.ErrEffortHasNoBudget
				if !errors.As(err, &noBudget) || input.Warnings.KeepRefusal(input.ModelID, "WithReasoning", noBudget.Effort,
					reasoning.ClaudeClampEffort(input.ModelID, noBudget.Effort, reasoning.ProviderBedrock), err) {
					return nil, nil, err
				}
				setAdaptive()
			}
		case reasoning.MechanismNovaReasoningConfig:
			setNova()
		case reasoning.MechanismGrokEffort:
			setGrok()
		case reasoning.MechanismGptOssEffort:
			setGptOss()
		case reasoning.MechanismGLMEffort:
			setGLM()
		}
		if additionalModelFields.Thinking != nil {
			if budget := additionalModelFields.Thinking.BudgetTokens; budget > 0 {
				ceiling := reasoning.ClaudeMaxTokensForBudget(budget, maxTokens)
				inferenceConfig.MaxTokens = aws.Int32(numutil.SaturateInt32(ceiling))
			}
		}
	case llms.ReasoningOff:
		off := reasoning.ResolveOff(input.ModelID, reasoning.ProviderBedrock)
		if off == reasoning.OffUnsupported {
			off = reasoning.InheritedOffWire(input.ModelID, reasoning.ProviderBedrock)
			if input.Warnings.KeepOffRefusal(input.ModelID, off) {
				return nil, nil, &reasoning.ErrReasoningOffUnsupported{Model: input.ModelID}
			}
		}
		switch off { //nolint:exhaustive // only the wires Bedrock has are handled; others are a no-op
		case reasoning.OffDisableClaude:
			additionalModelFields.Thinking = &converseThinkingPayload{Type: "disabled"}
		case reasoning.OffBetweenToolsClaude:
			additionalModelFields.Thinking = &converseThinkingPayload{Type: "between_tools"}
		case reasoning.OffEffortNone:
			familyFields = converseGrokFields{Reasoning: &converseGrokReasoning{Effort: reasoning.OpenAIDisableEffort}}
		}
	}

	// Adaptive-only models reject sampling params even without thinking.
	if reasoning.ClaudeRejectsSampling(input.ModelID) {
		inferenceConfig.Temperature = nil
		inferenceConfig.TopP = nil
	}
	if reasoning.ClaudeMutuallyExclusiveSampling(input.ModelID) &&
		inferenceConfig.Temperature != nil && inferenceConfig.TopP != nil {
		inferenceConfig.TopP = nil
	}

	if input.TopK != nil && isAnthropicModelID(input.ModelID) &&
		additionalModelFields.Thinking == nil &&
		!reasoning.ClaudeRejectsSampling(input.ModelID) {
		topK := claudeTopK(*input.TopK)
		additionalModelFields.TopK = &topK
	}
	if input.TopK != nil && GetProvider(input.ModelID) == "nova" && !novaClearsSampling {
		topK := novaTopK(*input.TopK)
		fields, _ := familyFields.(converseNovaFields)
		fields.InferenceConfig = &converseNovaInferenceConfig{TopK: &topK}
		familyFields = fields
	}
	switch {
	case familyFields != nil:
		converseInput.AdditionalModelRequestFields = document.NewLazyDocument(familyFields)
	case additionalModelFields != converseAdditionalModelRequestFields{}:
		converseInput.AdditionalModelRequestFields = document.NewLazyDocument(additionalModelFields)
	}

	// Native AWS structured output rides on the top-level OutputConfig.TextFormat,
	// independent of the provider-specific reasoning fields above.
	if err := applyConverseStructuredOutput(input, converseInput); err != nil {
		return nil, nil, err
	}
	fitConverseCacheTTLs(input.Warnings, input.ModelID, converseInput)

	return converseInput, origins, nil
}

// aiMessageAccumulator accumulates consecutive AI messages into a single assistant message
type aiMessageAccumulator struct {
	blocks       []types.ContentBlock
	thoughts     []reasoning.Block
	cacheControl *CacheControl

	earlierTexts, earlierCalls int
}

func (a *aiMessageAccumulator) startMessage() {
	a.earlierTexts, a.earlierCalls = 0, 0
	for _, block := range a.blocks {
		if _, ok := block.(*types.ContentBlockMemberToolUse); ok {
			a.earlierCalls++
		} else {
			a.earlierTexts++
		}
	}
}

// addTextContent adds text content to the accumulator
func (a *aiMessageAccumulator) addTextContent(content string, reasoningContent *reasoning.ContentReasoning) {
	if content != "" {
		a.blocks = append(a.blocks, &types.ContentBlockMemberText{Value: content})
	}

	for _, thought := range reasoningContent.Sequence() {
		thought.AfterTexts += a.earlierTexts
		thought.AfterToolCalls += a.earlierCalls
		a.thoughts = append(a.thoughts, thought)
	}
}

func converseCallID(id string) string {
	const longest = 64
	return toolcall.ShortenedID(toolcall.SpelledID(id), longest)
}

// addToolUse adds a tool use block to the accumulator
func (a *aiMessageAccumulator) addToolUse(toolCall *ToolCall) error {
	if toolCall == nil {
		return nil
	}

	a.blocks = append(a.blocks, &types.ContentBlockMemberToolUse{
		Value: types.ToolUseBlock{
			ToolUseId: aws.String(converseCallID(toolCall.ID)),
			Name:      aws.String(toolCall.Name),
			Input:     document.NewLazyDocument(toolCall.Arguments),
		},
	})

	return nil
}

// setCacheControl sets cache control if not already set
func (a *aiMessageAccumulator) setCacheControl(cacheControl *CacheControl) {
	if a.cacheControl == nil {
		a.cacheControl = cacheControl
	}
}

// build creates a Converse Message from accumulated data
func (a *aiMessageAccumulator) build() types.Message {
	placed := reasoning.Place(a.thoughts)
	content := make([]types.ContentBlock, 0, len(a.thoughts)+len(a.blocks))

	for _, block := range a.blocks {
		if _, ok := block.(*types.ContentBlockMemberToolUse); ok {
			content = append(content, converseReasoningBlocks(placed.BeforeToolCall())...)
		} else {
			content = append(content, converseReasoningBlocks(placed.BeforeText())...)
		}
		if text, ok := block.(*types.ContentBlockMemberText); !ok || strings.TrimSpace(text.Value) != "" {
			content = append(content, block)
		}
	}
	content = append(content, converseReasoningBlocks(placed.Rest())...)

	// Add cache point if needed
	if a.cacheControl != nil && len(content) > 0 {
		cacheBlock := types.CachePointBlock{
			Type: types.CachePointTypeDefault,
		}
		if a.cacheControl.TTL == "1h" {
			cacheBlock.Ttl = types.CacheTTLOneHour
		} else {
			cacheBlock.Ttl = types.CacheTTLFiveMinutes
		}
		content = append(content, &types.ContentBlockMemberCachePoint{
			Value: cacheBlock,
		})
	}

	return types.Message{
		Role:    types.ConversationRoleAssistant,
		Content: content,
	}
}

func converseReasoningBlocks(blocks []reasoning.Block) []types.ContentBlock {
	content := make([]types.ContentBlock, 0, len(blocks))
	for _, block := range blocks {
		if block.Redacted != nil {
			content = append(content, &types.ContentBlockMemberReasoningContent{
				Value: &types.ReasoningContentBlockMemberRedactedContent{Value: block.Redacted},
			})
			continue
		}
		content = append(content, &types.ContentBlockMemberReasoningContent{
			Value: &types.ReasoningContentBlockMemberReasoningText{
				Value: types.ReasoningTextBlock{
					Text:      aws.String(block.Text),
					Signature: ptrStringOrNil(string(block.Signature)),
				},
			},
		})
	}
	return content
}

// reset clears the accumulator
func (a *aiMessageAccumulator) reset() {
	*a = aiMessageAccumulator{}
}

// isEmpty returns true if no content has been accumulated
func (a *aiMessageAccumulator) isEmpty() bool {
	return len(a.blocks) == 0 && len(a.thoughts) == 0
}

// toolResultAccumulator accumulates consecutive tool result messages into a single user message
type toolResultAccumulator struct {
	resultBlocks []types.ContentBlock
}

// addToolResult adds a tool result block to the accumulator
func (t *toolResultAccumulator) addToolResult(toolResult *ToolResult) error {
	if toolResult == nil {
		return fmt.Errorf("tool message missing tool result")
	}

	t.resultBlocks = append(t.resultBlocks, &types.ContentBlockMemberToolResult{
		Value: types.ToolResultBlock{
			ToolUseId: aws.String(converseCallID(toolResult.ToolCallID)),
			Content: []types.ToolResultContentBlock{
				&types.ToolResultContentBlockMemberText{
					Value: toolResult.Content,
				},
			},
		},
	})

	return nil
}

// build creates a Converse Message from accumulated tool results
func (t *toolResultAccumulator) build() types.Message {
	return types.Message{
		Role:    types.ConversationRoleUser,
		Content: t.resultBlocks,
	}
}

// reset clears the accumulator
func (t *toolResultAccumulator) reset() {
	t.resultBlocks = nil
}

// isEmpty returns true if no tool results have been accumulated
func (t *toolResultAccumulator) isEmpty() bool {
	return len(t.resultBlocks) == 0
}

// convertMessages converts our messages to Converse format
// All consecutive AI messages (with or without tool calls) are combined into a single assistant message
// All consecutive tool result messages are combined into a single user message
// convertMessages also returns, for each Converse message, the MessageIndex of
// the first part merged into an assistant message, or -1 for a user message.
func (c *ConverseClient) convertMessages(messages []Message) ([]types.Message, []int, []types.SystemContentBlock, error) {
	var converseMessages []types.Message
	var origins []int
	var systemPrompts []types.SystemContentBlock

	aiAccum := &aiMessageAccumulator{}
	toolAccum := &toolResultAccumulator{}
	var aiFrom int

	// Helper to flush AI accumulator
	flushAI := func() error {
		if message := aiAccum.build(); len(message.Content) > 0 {
			converseMessages = append(converseMessages, message)
			origins = append(origins, aiFrom)
		}
		aiAccum.reset()
		return nil
	}

	// Helper to flush tool result accumulator
	flushToolResults := func() error {
		if !toolAccum.isEmpty() {
			converseMessages = append(converseMessages, toolAccum.build())
			origins = append(origins, -1)
			toolAccum.reset()
		}
		return nil
	}

	var humanBlocks []types.ContentBlock
	flushHuman := func() {
		if len(humanBlocks) == 0 {
			return
		}
		if last := len(converseMessages) - 1; last >= 0 && converseMessages[last].Role == types.ConversationRoleUser {
			converseMessages[last].Content = append(converseMessages[last].Content, humanBlocks...)
		} else {
			converseMessages = append(converseMessages, types.Message{
				Role:    types.ConversationRoleUser,
				Content: humanBlocks,
			})
			origins = append(origins, -1)
		}
		humanBlocks = nil
	}

	for i, msg := range messages {
		switch msg.Role {
		case llms.ChatMessageTypeSystem:
			if msg.Content == "" {
				continue
			}
			systemPrompts = append(systemPrompts, &types.SystemContentBlockMemberText{
				Value: msg.Content,
			})

		case llms.ChatMessageTypeHuman:
			// Flush all pending accumulators before user message
			if err := flushAI(); err != nil {
				return nil, nil, nil, err
			}
			if err := flushToolResults(); err != nil {
				return nil, nil, nil, err
			}

			converseMsg, err := c.convertUserOrAssistantMessage(msg)
			if err != nil {
				return nil, nil, nil, err
			}
			if msg.CacheControl != nil {
				converseMsg.Content = append(converseMsg.Content, c.createCachePointBlock(msg.CacheControl))
			}
			humanBlocks = append(humanBlocks, converseMsg.Content...)

			if nextSpeakingRole(messages, i) != llms.ChatMessageTypeHuman {
				flushHuman()
			}

		case llms.ChatMessageTypeAI:
			// Flush tool results if any before processing AI message
			if err := flushToolResults(); err != nil {
				return nil, nil, nil, err
			}

			if aiAccum.isEmpty() {
				aiFrom = msg.MessageIndex
			}
			if i > 0 && messages[i-1].MessageIndex != msg.MessageIndex {
				aiAccum.startMessage()
			}
			// Accumulate AI message content and tool calls
			if msg.ToolCall != nil {
				// Add tool call to accumulator
				if err := aiAccum.addToolUse(msg.ToolCall); err != nil {
					return nil, nil, nil, err
				}
			} else {
				// Add text content to accumulator
				aiAccum.addTextContent(msg.Content, msg.Reasoning)
			}

			// Set cache control if present
			aiAccum.setCacheControl(msg.CacheControl)

			if nextSpeakingRole(messages, i) != llms.ChatMessageTypeAI {
				if err := flushAI(); err != nil {
					return nil, nil, nil, err
				}
			}

		case llms.ChatMessageTypeTool:
			// Flush AI if any before processing tool results
			if err := flushAI(); err != nil {
				return nil, nil, nil, err
			}

			// Accumulate tool result
			if err := toolAccum.addToolResult(msg.ToolResult); err != nil {
				return nil, nil, nil, err
			}

			if nextSpeakingRole(messages, i) != llms.ChatMessageTypeTool {
				if err := flushToolResults(); err != nil {
					return nil, nil, nil, err
				}
			}
		}
	}

	// Flush any remaining accumulated messages
	if err := flushAI(); err != nil {
		return nil, nil, nil, err
	}
	if err := flushToolResults(); err != nil {
		return nil, nil, nil, err
	}

	return converseMessages, origins, systemPrompts, nil
}

// createCachePointBlock creates a cache point block from cache control
func (c *ConverseClient) createCachePointBlock(cacheControl *CacheControl) *types.ContentBlockMemberCachePoint {
	cacheBlock := types.CachePointBlock{
		Type: types.CachePointTypeDefault,
	}
	if cacheControl.TTL == "1h" {
		cacheBlock.Ttl = types.CacheTTLOneHour
	} else {
		cacheBlock.Ttl = types.CacheTTLFiveMinutes
	}
	return &types.ContentBlockMemberCachePoint{
		Value: cacheBlock,
	}
}

// addCachePointToMessages adds cachePoint to the last message for conversation history caching
func (c *ConverseClient) addCachePointToMessages(messages []types.Message) {
	if len(messages) == 0 {
		return
	}

	// Add cachePoint to the last message's content
	lastMsg := &messages[len(messages)-1]
	lastMsg.Content = append(lastMsg.Content, &types.ContentBlockMemberCachePoint{
		Value: types.CachePointBlock{
			Type: types.CachePointTypeDefault,
			Ttl:  types.CacheTTLFiveMinutes,
		},
	})
}

func nextSpeakingRole(messages []Message, from int) llms.ChatMessageType {
	for _, msg := range messages[from+1:] {
		if msg.Role != llms.ChatMessageTypeSystem && !isEmptyAssistantPart(msg) {
			return msg.Role
		}
	}

	return ""
}

func isEmptyAssistantPart(msg Message) bool {
	return msg.Role == llms.ChatMessageTypeAI && msg.ToolCall == nil && msg.Content == "" &&
		len(msg.Reasoning.Sequence()) == 0
}

// ErrUnsupportedImageFormat reports a binary part whose MIME type is not an image
// format the door sends; binary parts reach Bedrock only as images.
var ErrUnsupportedImageFormat = errors.New("bedrock: a binary part must be an image this door can send")

func (c *ConverseClient) convertUserOrAssistantMessage(msg Message) (types.Message, error) {
	var role types.ConversationRole
	if msg.Role == llms.ChatMessageTypeHuman {
		role = types.ConversationRoleUser
	} else {
		role = types.ConversationRoleAssistant
	}

	var contentBlocks []types.ContentBlock

	switch {
	case msg.Type == AnthropicMessageTypeImage && msg.Content != "":
		format := mimeTypeToFormat(msg.MimeType)
		if format == "" {
			return types.Message{}, fmt.Errorf("%w: %s", ErrUnsupportedImageFormat, msg.MimeType)
		}
		contentBlocks = append(contentBlocks, &types.ContentBlockMemberImage{
			Value: types.ImageBlock{
				Format: types.ImageFormat(format),
				Source: &types.ImageSourceMemberBytes{Value: []byte(msg.Content)},
			},
		})
	case msg.Content != "":
		contentBlocks = append(contentBlocks, &types.ContentBlockMemberText{
			Value: msg.Content,
		})
	}

	// Handle tool calls
	if msg.ToolCall != nil {
		contentBlocks = append(contentBlocks, &types.ContentBlockMemberToolUse{
			Value: types.ToolUseBlock{
				ToolUseId: aws.String(converseCallID(msg.ToolCall.ID)),
				Name:      aws.String(msg.ToolCall.Name),
				Input:     document.NewLazyDocument(msg.ToolCall.Arguments),
			},
		})
	}

	return types.Message{
		Role:    role,
		Content: contentBlocks,
	}, nil
}

// convertToolsToToolConfig converts llms.Tool to Converse ToolConfiguration
func (c *ConverseClient) convertToolsToToolConfig(tools []llms.Tool, choice any) (*types.ToolConfiguration, error) {
	var converseTools []types.Tool

	for _, tool := range tools {
		if tool.Function == nil {
			continue
		}

		toolSpec := types.ToolSpecification{
			Name:        aws.String(tool.Function.Name),
			Description: ptrStringOrNil(tool.Function.Description),
		}

		parameters := toolcall.Schema(tool.Function.Parameters)
		if !isSmithyValidObject(parameters) {
			var err error
			if parameters, err = toolcall.SchemaValue(parameters); err != nil {
				return nil, fmt.Errorf("failed to convert the parameters of tool %q: %w", tool.Function.Name, err)
			}
		}
		toolSpec.InputSchema = &types.ToolInputSchemaMemberJson{
			Value: document.NewLazyDocument(parameters),
		}

		converseTools = append(converseTools, &types.ToolMemberToolSpec{
			Value: toolSpec,
		})
	}

	return &types.ToolConfiguration{
		Tools:      converseTools,
		ToolChoice: converseToolChoice(choice),
	}, nil
}

func withoutReasoning(messages []Message) []Message {
	stripped := slices.Clone(messages)
	for i := range stripped {
		stripped[i].Reasoning = nil
	}
	return stripped
}

func withReasoning(
	messages []Message, model string, keep func(*reasoning.ContentReasoning, string) *reasoning.ContentReasoning,
) []Message {
	kept := slices.Clone(messages)
	for i := range kept {
		kept[i].Reasoning = keep(kept[i].Reasoning, model)
	}
	return kept
}

func carriesToolBlocks(messages []types.Message) bool {
	for _, message := range messages {
		for _, block := range message.Content {
			switch block.(type) {
			case *types.ContentBlockMemberToolUse, *types.ContentBlockMemberToolResult:
				return true
			}
		}
	}
	return false
}

func converseToolChoice(choice any) types.ToolChoice {
	switch kind, name := llms.ClassifyToolChoice(choice); kind {
	case llms.ToolChoiceNamed:
		return &types.ToolChoiceMemberTool{Value: types.SpecificToolChoice{Name: &name}}
	case llms.ToolChoiceAny:
		return &types.ToolChoiceMemberAny{}
	default:
		return &types.ToolChoiceMemberAuto{}
	}
}

type converseToolCallBuilder struct {
	id        string
	name      string
	arguments strings.Builder
}

func (b *converseToolCallBuilder) input() string {
	if b.arguments.Len() == 0 {
		return "{}"
	}
	return b.arguments.String()
}

func (b *converseToolCallBuilder) streamingCall() streaming.ToolCall {
	return streaming.ToolCall{ID: b.id, Name: b.name, Arguments: b.input()}
}

func (b *converseToolCallBuilder) toolCall() llms.ToolCall {
	return llms.ToolCall{
		ID:   b.id,
		Type: "function",
		FunctionCall: &llms.FunctionCall{
			Name:      b.name,
			Arguments: b.input(),
		},
	}
}

func callWithWholeAnswer(ctx context.Context, callback streaming.Callback, resp *llms.ContentResponse) error {
	defer streaming.CallWithDone(ctx, callback) //nolint:errcheck

	for _, choice := range resp.Choices {
		for _, part := range choice.Message().Parts {
			if err := callWithPart(ctx, callback, part); err != nil {
				return err
			}
		}
	}
	return nil
}

func callWithPart(ctx context.Context, callback streaming.Callback, part llms.ContentPart) error {
	switch part := part.(type) {
	case llms.TextContent:
		if err := streaming.CallWithReasoning(ctx, callback, part.Reasoning); err != nil {
			return err
		}
		return streaming.CallWithText(ctx, callback, part.Text)
	case llms.ToolCall:
		return streaming.CallWithToolCall(ctx, callback,
			streaming.NewToolCall(part.ID, part.FunctionCall.Name, part.FunctionCall.Arguments))
	}
	return nil
}

// handleNonStreamingResponse handles non-streaming responses
func (c *ConverseClient) handleNonStreamingResponse(ctx context.Context, input *bedrockruntime.ConverseInput) (*llms.ContentResponse, error) {
	response, err := c.client.Converse(ctx, input)
	if err != nil {
		return nil, fmt.Errorf("converse API call failed: %w", err)
	}

	return c.convertConverseResponse(response, aws.ToString(input.ModelId))
}

// handleStreamingResponse handles streaming responses
func (c *ConverseClient) handleStreamingResponse(
	ctx context.Context, input *bedrockruntime.ConverseInput, callback streaming.Callback, warn *llms.Warnings,
) (*llms.ContentResponse, error) {
	streamInput := &bedrockruntime.ConverseStreamInput{
		ModelId:                      input.ModelId,
		Messages:                     input.Messages,
		System:                       input.System,
		InferenceConfig:              input.InferenceConfig,
		ToolConfig:                   input.ToolConfig,
		AdditionalModelRequestFields: input.AdditionalModelRequestFields,

		AdditionalModelResponseFieldPaths: input.AdditionalModelResponseFieldPaths,
		// Without this the schema silently vanishes on ConverseStream while
		// non-streaming works — structured output must ride both paths.
		OutputConfig: input.OutputConfig,
	}

	response, err := c.client.ConverseStream(ctx, streamInput)
	if err != nil {
		return nil, fmt.Errorf("converse stream API call failed: %w", err)
	}

	return c.processStreamingResponse(ctx, response, callback, aws.ToString(input.ModelId), warn)
}

func deliverToolCall(
	ctx context.Context, callback streaming.Callback, builder *converseToolCallBuilder,
) (llms.ToolCall, error) {
	if callback != nil {
		chunk := streaming.Chunk{Type: streaming.ChunkTypeToolCall, ToolCall: builder.streamingCall()}
		if err := callback(ctx, chunk); err != nil {
			return llms.ToolCall{}, err
		}
	}

	return builder.toolCall(), nil
}

type answerBlock struct {
	index int32
	text  strings.Builder
	call  *llms.ToolCall
}

type answerBlocks []*answerBlock

func (b *answerBlocks) text(index int32, delta string) {
	for _, block := range *b {
		if block.index == index && block.call == nil {
			block.text.WriteString(delta)
			return
		}
	}
	block := &answerBlock{index: index}
	block.text.WriteString(delta)
	*b = append(*b, block)
}

func (b *answerBlocks) toolCall(index int32, call llms.ToolCall) {
	*b = append(*b, &answerBlock{index: index, call: &call})
}

func (b answerBlocks) answer() answer.Parts {
	sorted := slices.SortedStableFunc(slices.Values(b), func(x, y *answerBlock) int { return cmp.Compare(x.index, y.index) })
	var parts answer.Parts
	for _, block := range sorted {
		if block.call != nil {
			parts.ToolCall(*block.call)
			continue
		}
		parts.Text(block.text.String())
	}
	return parts
}

func salvageToolCalls(
	ctx context.Context, callback streaming.Callback, pending map[int32]*converseToolCallBuilder,
) ([]llms.ToolCall, error) {
	calls := make([]llms.ToolCall, 0, len(pending))
	for _, index := range slices.Sorted(maps.Keys(pending)) {
		call, err := deliverToolCall(ctx, callback, pending[index])
		if err != nil {
			return calls, err
		}
		calls = append(calls, call)
	}

	return calls, nil
}

func (c *ConverseClient) processStreamingResponse(
	ctx context.Context, response *bedrockruntime.ConverseStreamOutput, callback streaming.Callback,
	modelID string, warn *llms.Warnings,
) (*llms.ContentResponse, error) {
	var fullContent strings.Builder
	var reasoningDeltas converseReasoningStream
	var toolCalls []llms.ToolCall
	var blocks answerBlocks
	var stopReason string
	var stopFields document.Interface
	var streamErr error
	var usage *types.TokenUsage
	var stopped bool
	currentToolCalls := make(map[int32]*converseToolCallBuilder) // Track streaming tool calls by content block index

	defer streaming.CallWithDone(ctx, callback)

	stream := response.GetStream()
	defer stream.Close()

DoStream:
	for event := range stream.Events() {
		if ctx.Err() != nil {
			break
		}
		switch e := event.(type) {
		case *types.ConverseStreamOutputMemberContentBlockDelta:
			if e.Value.Delta != nil {
				switch delta := e.Value.Delta.(type) {
				case *types.ContentBlockDeltaMemberText:
					fullContent.WriteString(delta.Value)
					blocks.text(aws.ToInt32(e.Value.ContentBlockIndex), delta.Value)
					reasoningDeltas.answer(aws.ToInt32(e.Value.ContentBlockIndex), delta.Value)
					if callback != nil {
						chunk := streaming.Chunk{
							Type:    streaming.ChunkTypeText,
							Content: delta.Value,
						}
						if err := callback(ctx, chunk); err != nil {
							streamErr = err
							break DoStream
						}
					}
				case *types.ContentBlockDeltaMemberReasoningContent:
					text := reasoningDeltas.add(aws.ToInt32(e.Value.ContentBlockIndex), delta.Value)
					if text != "" && callback != nil {
						chunk := streaming.Chunk{
							Type:      streaming.ChunkTypeReasoning,
							Reasoning: &reasoning.ContentReasoning{Content: text},
						}
						if err := callback(ctx, chunk); err != nil {
							streamErr = err
							break DoStream
						}
					}
				case *types.ContentBlockDeltaMemberToolUse:
					if delta.Value.Input != nil {
						if builder, ok := currentToolCalls[aws.ToInt32(e.Value.ContentBlockIndex)]; ok {
							builder.arguments.WriteString(*delta.Value.Input)
						}
					}
				}
			}
		case *types.ConverseStreamOutputMemberContentBlockStart:
			if e.Value.Start != nil {
				if toolUse, ok := e.Value.Start.(*types.ContentBlockStartMemberToolUse); ok {
					reasoningDeltas.toolCall(aws.ToInt32(e.Value.ContentBlockIndex))
					currentToolCalls[aws.ToInt32(e.Value.ContentBlockIndex)] = &converseToolCallBuilder{
						id:   aws.ToString(toolUse.Value.ToolUseId),
						name: aws.ToString(toolUse.Value.Name),
					}
				}
			}
		case *types.ConverseStreamOutputMemberContentBlockStop:
			index := aws.ToInt32(e.Value.ContentBlockIndex)
			if builder, ok := currentToolCalls[index]; ok {
				delete(currentToolCalls, index)
				call, err := deliverToolCall(ctx, callback, builder)
				if err != nil {
					streamErr = err
					break DoStream
				}
				toolCalls = append(toolCalls, call)
				blocks.toolCall(index, call)
			}
		case *types.ConverseStreamOutputMemberMessageStop:
			// The terminal event carries the stop reason (end_turn, tool_use,
			// max_tokens, guardrail_intervened, content_filtered, ...).
			stopReason = string(e.Value.StopReason)
			stopFields = e.Value.AdditionalModelResponseFields
			stopped = true
			// Stream completed - ensure any remaining tool calls are added
			pending := slices.Sorted(maps.Keys(currentToolCalls))
			salvaged, err := salvageToolCalls(ctx, callback, currentToolCalls)
			toolCalls = append(toolCalls, salvaged...)
			for i, call := range salvaged {
				blocks.toolCall(pending[i], call)
			}
			currentToolCalls = nil
			if err != nil {
				streamErr = err
				break DoStream
			}
		case *types.ConverseStreamOutputMemberMetadata:
			usage = e.Value.Usage
		}
	}

	if streamErr == nil {
		streamErr = streamEndError(ctx, stopped, stream.Err())
	}
	if usage == nil {
		warn.AddUsageLost(modelID, "the stream ended before its metadata event")
	}

	choice := &llms.ContentChoice{
		Content:        fullContent.String(),
		ToolCalls:      toolCalls,
		GenerationInfo: make(map[string]any),
		Reasoning:      reasoningDeltas.result().WrittenBy(modelID),
		StopReason:     stopReason,
		Truncated:      llms.IsTruncated(stopReason),
	}
	choice.Parts = blocks.answer().With(choice.Reasoning)
	applyConverseUsage(choice.GenerationInfo, usage)

	result := &llms.ContentResponse{
		Choices: []*llms.ContentChoice{choice},
	}
	if streamErr == nil {
		streamErr = claudeRefusal(modelID, choice, stopFields)
	}

	return result, streamErr
}

func claudeRefusal(modelID string, choice *llms.ContentChoice, fields document.Interface) error {
	if choice.StopReason != string(types.StopReasonContentFiltered) || !reasoning.IsClaude(modelID) {
		return nil
	}
	var sent struct {
		StopDetails anthropicStopDetails `json:"stop_details"`
	}
	if fields != nil {
		if raw, err := fields.MarshalSmithyDocument(); err == nil {
			_ = json.Unmarshal(raw, &sent)
		}
	}
	tokens := func(name string) int {
		count, _ := choice.GenerationInfo[name].(int)
		return count
	}
	return &llms.ErrModelRefusal{
		Provider:                 providerBedrock,
		Message:                  choice.Content,
		Category:                 sent.StopDetails.Category,
		Explanation:              sent.StopDetails.Explanation,
		InputTokens:              tokens("input_tokens"),
		OutputTokens:             tokens("output_tokens"),
		CacheCreationInputTokens: tokens("CacheCreationInputTokens"),
		CacheReadInputTokens:     tokens("CacheReadInputTokens"),
	}
}

func applyConverseUsage(info map[string]any, usage *types.TokenUsage) {
	if info == nil || usage == nil {
		return
	}

	var promptTokens int
	if usage.InputTokens != nil {
		info["input_tokens"] = int(*usage.InputTokens)
		promptTokens += int(*usage.InputTokens)
	}
	if usage.OutputTokens != nil {
		info["output_tokens"] = int(*usage.OutputTokens)
		info["CompletionTokens"] = int(*usage.OutputTokens)
	}
	if usage.TotalTokens != nil {
		info["total_tokens"] = int(*usage.TotalTokens)
		info["TotalTokens"] = int(*usage.TotalTokens)
	}
	if usage.CacheReadInputTokens != nil {
		info["cacheReadInputTokens"] = int(*usage.CacheReadInputTokens)
		info["CacheReadInputTokens"] = int(*usage.CacheReadInputTokens)
		info["PromptCachedTokens"] = int(*usage.CacheReadInputTokens)
		promptTokens += int(*usage.CacheReadInputTokens)
	}
	if usage.CacheWriteInputTokens != nil {
		info["cacheWriteInputTokens"] = int(*usage.CacheWriteInputTokens)
		info["CacheCreationInputTokens"] = int(*usage.CacheWriteInputTokens)
		promptTokens += int(*usage.CacheWriteInputTokens)
	}
	info["PromptTokens"] = promptTokens
}

type converseReasoningStream struct {
	streamedReasoning
}

func (a *converseReasoningStream) add(index int32, delta types.ReasoningContentBlockDelta) (readableText string) {
	switch block := delta.(type) {
	case *types.ReasoningContentBlockDeltaMemberText:
		a.text(index, block.Value)
		return block.Value
	case *types.ReasoningContentBlockDeltaMemberSignature:
		a.signature(index, block.Value)
	case *types.ReasoningContentBlockDeltaMemberRedactedContent:
		a.encrypted(index, block.Value)
	}
	return ""
}

// convertConverseResponse converts Converse response to ContentResponse
func (c *ConverseClient) convertConverseResponse(
	response *bedrockruntime.ConverseOutput, modelID string,
) (*llms.ContentResponse, error) {
	if response.Output == nil {
		return &llms.ContentResponse{}, nil
	}

	choice := &llms.ContentChoice{
		GenerationInfo: make(map[string]any),
	}
	var thoughts reasoning.Collector
	var parts answer.Parts

	// Handle different output types
	switch output := response.Output.(type) {
	case *types.ConverseOutputMemberMessage:
		// Process message content
		for _, contentBlock := range output.Value.Content {
			switch block := contentBlock.(type) {
			case *types.ContentBlockMemberText:
				choice.Content += block.Value
				parts.Text(block.Value)
				if block.Value != "" {
					thoughts.Text()
				}
			case *types.ContentBlockMemberToolUse:
				// Convert tool use to ToolCall
				// Extract input from document.LazyDocument
				var argsJSON []byte
				var err error
				if block.Value.Input != nil {
					argsJSON, err = block.Value.Input.MarshalSmithyDocument()
					if err != nil {
						return nil, fmt.Errorf("failed to marshal tool input document: %w", err)
					}
				}
				toolCall := llms.ToolCall{
					ID:   aws.ToString(block.Value.ToolUseId),
					Type: "function",
					FunctionCall: &llms.FunctionCall{
						Name:      aws.ToString(block.Value.Name),
						Arguments: toolcall.Normalize(string(argsJSON)),
					},
				}
				choice.ToolCalls = append(choice.ToolCalls, toolCall)
				parts.ToolCall(toolCall)
				thoughts.ToolCall()
			case *types.ContentBlockMemberReasoningContent:
				switch content := block.Value.(type) {
				case *types.ReasoningContentBlockMemberReasoningText:
					var sig []byte
					if content.Value.Signature != nil {
						sig = []byte(*content.Value.Signature)
					}
					thoughts.Thought(aws.ToString(content.Value.Text), sig)
				case *types.ReasoningContentBlockMemberRedactedContent:
					thoughts.Encrypted(content.Value)
				}
			}
		}
	}
	choice.Reasoning = thoughts.Reasoning().WrittenBy(modelID)
	choice.Parts = parts.With(choice.Reasoning)

	// The stop reason lives on the response, not inside types.Message. Surfacing it
	// distinguishes end_turn from tool_use, max_tokens, guardrail_intervened,
	// content_filtered and malformed-output states.
	choice.StopReason = string(response.StopReason)
	choice.Truncated = llms.IsTruncated(string(response.StopReason))

	applyConverseUsage(choice.GenerationInfo, response.Usage)

	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{choice},
	}, claudeRefusal(modelID, choice, response.AdditionalModelResponseFields)
}

// Helper methods for model detection

func (c *ConverseClient) supportsReasoning(modelID string) bool {
	return reasoning.IsReasoningModel(modelID)
}

func converseTakesNamedToolChoice(modelID string) bool {
	id := strings.ToLower(modelID)
	return strings.HasPrefix(id, "arn:") || isAnthropicModelID(id) || GetProvider(id) == "nova"
}

// isAnthropicModelID reports whether the Bedrock model ID belongs to the Claude
// family (with or without a region prefix such as "us.").
func isAnthropicModelID(modelID string) bool {
	return strings.Contains(modelID, "anthropic.claude")
}

func ptrStringOrNil(s string) *string {
	if s == "" {
		return nil
	}
	return &s
}

func vendorRefusal(err error, origins []int) error {
	var apiErr smithy.APIError
	if !errors.As(err, &apiErr) {
		return err
	}
	return vendorerr.Classify(err, 0, apiErr.ErrorMessage(), origins)
}
