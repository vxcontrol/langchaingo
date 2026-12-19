//nolint:all
package googleai

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"slices"
	"strconv"
	"strings"

	"github.com/vxcontrol/langchaingo/internal/imageutil"
	"github.com/vxcontrol/langchaingo/internal/numutil"
	"github.com/vxcontrol/langchaingo/internal/streamend"
	"github.com/vxcontrol/langchaingo/internal/toolcall"
	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
	"github.com/vxcontrol/langchaingo/llms/streaming"
	"github.com/vxcontrol/langchaingo/llms/structuredoutput"

	"google.golang.org/genai"
)

const providerGoogleAI = "googleai"

var (
	ErrNoContentInResponse   = errors.New("no content in generation response")
	ErrUnknownPartInResponse = errors.New("unknown part type in generation response")
	ErrInvalidMimeType       = errors.New("invalid mime type on content")
)

const (
	CITATIONS                         = "citations"
	SAFETY                            = "safety"
	RoleSystem                        = "system"
	RoleModel                         = "model"
	RoleUser                          = "user"
	RoleTool                          = "tool"
	ResponseMIMETypeJson              = "application/json"
	GENERATED_FUNCTION_CALL_ID_PREFIX = "fcall_"
)

// ensureFunctionCallID generates a unique ID if the provided ID is empty.
// Generated IDs use the format "fcall_{16_hex_chars}" to distinguish them from backend-provided IDs.
func ensureFunctionCallID(id string) string {
	if id != "" {
		return id
	}

	// Generate 8 random bytes = 16 hex characters
	bytes := make([]byte, 8)
	if _, err := rand.Read(bytes); err != nil {
		// Fallback to deterministic ID if random generation fails
		return GENERATED_FUNCTION_CALL_ID_PREFIX + "00000000"
	}

	return GENERATED_FUNCTION_CALL_ID_PREFIX + hex.EncodeToString(bytes)
}

// cleanFunctionCallID removes generated ID prefix when sending to LLM backend.
// If ID has the generated prefix, returns empty string; otherwise returns the original ID.
func cleanFunctionCallID(id string) string {
	if strings.HasPrefix(id, GENERATED_FUNCTION_CALL_ID_PREFIX) {
		return ""
	}
	return id
}

// extractThoughtSignature extracts the thought signature from ContentReasoning if present.
func extractThoughtSignature(r *reasoning.ContentReasoning) []byte {
	if r == nil {
		return nil
	}
	return r.Signature
}

// Call implements the [llms.Model] interface.
func (g *GoogleAI) Call(ctx context.Context, prompt string, options ...llms.CallOption) (string, error) {
	return llms.GenerateFromSinglePrompt(ctx, g, prompt, options...)
}

// GenerateContent implements the [llms.Model] interface.
func (g *GoogleAI) GenerateContent(
	ctx context.Context,
	messages []llms.MessageContent,
	options ...llms.CallOption,
) (resp *llms.ContentResponse, err error) { //nolint:nonamedreturns
	// Emit exactly one closing callback: HandleLLMError on any error (transport,
	// config or a structured-output validation failure), otherwise
	// HandleLLMGenerateContentEnd — consistent across every provider adapter.
	if g.CallbacksHandler != nil {
		g.CallbacksHandler.HandleLLMGenerateContentStart(ctx, messages)
		defer func() {
			if err != nil {
				g.CallbacksHandler.HandleLLMError(ctx, err)
			} else {
				g.CallbacksHandler.HandleLLMGenerateContentEnd(ctx, resp)
			}
		}()
	}

	opts := llms.CallOptions{
		Model:          getStringPointer(g.opts.DefaultModel),
		CandidateCount: getIntPointer(g.opts.DefaultCandidateCount),
		MaxTokens:      getIntPointer(g.opts.DefaultMaxTokens),
	}
	if g.opts.topPFromCaller || g.opts.DefaultTopP != 0 {
		opts.TopP = getFloatPointer(g.opts.DefaultTopP)
	}
	if g.opts.topKFromCaller || g.opts.DefaultTopK != 0 {
		opts.TopK = getIntPointer(g.opts.DefaultTopK)
	}
	for _, opt := range options {
		opt(&opts)
	}
	if temperature, ok := g.opts.defaultTemperature(); ok && opts.Temperature == nil {
		opts.Temperature = &temperature
	}
	if err := opts.ValidateReasoning(); err != nil {
		return nil, err
	}
	if err := llms.CheckToolCalls(messages); err != nil {
		return nil, err
	}
	warn := &llms.Warnings{}
	rules := &geminiRules{model: opts.GetModel(), lookup: func() geminiReport { return g.geminiReport(ctx, opts.GetModel()) }}
	toolsSent, err := warn.ToolsWithAFunction(opts.GetModel(), opts.Tools)
	if err != nil {
		return nil, err
	}
	opts.Tools = toolsSent
	if endsOnTheModel(messages) && reasoning.GeminiRejectsAssistantPrefill(opts.GetModel()) {
		return nil, &reasoning.ErrAssistantPrefillUnsupported{Model: opts.GetModel()}
	}
	if len(opts.Tools) > 0 && reasoning.GeminiServesNoFunctionCalling(opts.GetModel()) {
		return nil, &reasoning.ErrFunctionCallingUnsupported{Model: opts.GetModel()}
	}
	config := newGenerationConfig(opts)

	// Check for cached content
	if opts.Metadata != nil {
		if cachedContentName, ok := opts.Metadata["CachedContentName"].(string); ok && cachedContentName != "" {
			config.CachedContent = cachedContentName
		}
	}

	// Handle response MIME type, JSON mode and structured output
	if err := applyGoogleResponseFormat(config, &opts); err != nil {
		return nil, err
	}

	// Handle thinking configuration for reasoning models
	tc, err := resolveThinkingConfig(opts.GetModel(), opts.Reasoning, opts.GetMaxTokens())
	switch {
	case (tc != nil || err != nil) && rules.thinksNever():
		tc, err = nil, nil
	case tc == nil && err == nil && opts.Reasoning.ResolveMode() == llms.ReasoningOn && rules.thinks():
		tc = &genai.ThinkingConfig{IncludeThoughts: true}
	}
	var refusal *reasoning.ErrReasoningOffUnsupported
	if errors.As(err, &refusal) {
		off := reasoning.InheritedOffWire(opts.GetModel(), reasoning.ProviderGoogleAI)
		if !warn.KeepOffRefusal(opts.GetModel(), off) {
			tc, err = offThinkingConfig(off), nil
		}
	}
	if err != nil {
		return nil, err
	}
	if tc != nil {
		config.ThinkingConfig = tc
	}

	// Convert tools
	if len(opts.Tools) > 0 {
		tools, err := convertTools(opts.Tools)
		if err != nil {
			return nil, err
		}
		config.Tools = tools
	}
	if len(config.Tools) == 0 {
		warn.AddToolChoiceWithoutTools(opts.GetModel(), opts.ToolChoice)
	} else if toolConfig := googleToolConfig(opts.ToolChoice); toolConfig != nil {
		config.ToolConfig = toolConfig
	}

	// Add safety settings
	config.SafetySettings = []*genai.SafetySetting{
		{
			Category:  genai.HarmCategoryDangerousContent,
			Threshold: convertHarmBlockThreshold(g.opts.HarmThreshold),
		},
		{
			Category:  genai.HarmCategoryHarassment,
			Threshold: convertHarmBlockThreshold(g.opts.HarmThreshold),
		},
		{
			Category:  genai.HarmCategoryHateSpeech,
			Threshold: convertHarmBlockThreshold(g.opts.HarmThreshold),
		},
		{
			Category:  genai.HarmCategorySexuallyExplicit,
			Threshold: convertHarmBlockThreshold(g.opts.HarmThreshold),
		},
	}

	reportGoogleAIOptions(warn, opts.GetModel(), opts, tc)
	rules.fitSampling(warn, opts, config)
	dropWhatTheModelDoesNotTake(warn, opts.GetModel(), opts, config,
		g.client.ClientConfig().Backend == genai.BackendVertexAI)
	clampNonStreamingOutputLimit(warn, opts.GetModel(), opts, config)
	rules.addInherited(warn)

	var response *llms.ContentResponse

	if len(messages) == 1 {
		theMessage := messages[0]
		if theMessage.Role != llms.ChatMessageTypeHuman {
			return nil, fmt.Errorf("got %v message role, want human", theMessage.Role)
		}
		response, err = g.generateFromSingleMessage(ctx, opts.GetModel(), theMessage.Parts, config, &opts)
	} else {
		response, err = g.generateFromMessages(ctx, opts.GetModel(), messages, config, &opts)
	}
	if response != nil {
		response.Warnings = warn.List()
	}
	if err != nil {
		return response, err
	}

	if err := llms.CheckTruncation(response, opts); err != nil {
		return response, err
	}

	// When structured output was requested, validate each normal-final candidate
	// against the original schema; the response is returned with the typed error.
	if err := validateGoogleStructuredOutput(&opts, response); err != nil {
		return response, err
	}

	return response, nil
}

// applyGoogleResponseFormat sets the generation config's response format from the
// call options. With a per-call StructuredOutput it sets ResponseJsonSchema (never
// ResponseSchema at the same time) plus application/json; otherwise it keeps the
// pre-existing schema-less JSON mode / ResponseMIMEType behavior unchanged.
func applyGoogleResponseFormat(config *genai.GenerateContentConfig, opts *llms.CallOptions) error {
	if so := opts.StructuredOutput; so != nil {
		if err := opts.ValidateStructuredOutput(); err != nil {
			return err
		}
		switch opts.GetResponseMIMEType() {
		case "", ResponseMIMETypeJson:
			config.ResponseMIMEType = ResponseMIMETypeJson
		default:
			return &llms.ErrStructuredOutputConflict{
				Provider: providerGoogleAI,
				Detail:   "structured output requires the application/json response MIME type",
			}
		}
		// Decode the raw schema into a document, preserving large integers via
		// json.Number instead of degrading them to float64.
		dec := json.NewDecoder(bytes.NewReader(so.Schema))
		dec.UseNumber()
		var schemaDoc any
		if err := dec.Decode(&schemaDoc); err != nil {
			return fmt.Errorf("%w: %w", llms.ErrStructuredOutputConfig, err)
		}
		config.ResponseJsonSchema = schemaDoc
		return nil
	}

	// Schema-less behavior (unchanged from before structured output existed).
	switch {
	case opts.ResponseMIMEType != nil && opts.JSONMode:
		return fmt.Errorf("conflicting options, can't use JSONMode and ResponseMIMEType together")
	case opts.ResponseMIMEType != nil && !opts.JSONMode:
		config.ResponseMIMEType = opts.GetResponseMIMEType()
	case opts.GetResponseMIMEType() == "" && opts.JSONMode:
		config.ResponseMIMEType = ResponseMIMETypeJson
	}
	return nil
}

// validateGoogleStructuredOutput validates each normal-final (STOP) candidate
// against the original schema. MAX_TOKENS, safety, recitation, blocklist and tool
// outcomes keep their prior semantics and are not validated as final JSON.
func validateGoogleStructuredOutput(opts *llms.CallOptions, resp *llms.ContentResponse) error {
	so := opts.StructuredOutput
	if so == nil {
		return nil
	}
	return structuredoutput.ValidateFinalChoices(
		so.Schema, providerGoogleAI, opts.GetModel(), string(genai.FinishReasonStop), resp)
}

func (g *GoogleAI) generateFromSingleMessage(
	ctx context.Context,
	model string,
	parts []llms.ContentPart,
	config *genai.GenerateContentConfig,
	opts *llms.CallOptions,
) (*llms.ContentResponse, error) {
	convertedParts, err := convertParts(parts)
	if err != nil {
		return nil, err
	}

	content := []*genai.Content{{
		Parts: convertedParts,
		Role:  RoleUser,
	}}

	if opts.StreamingFunc == nil {
		resp, err := g.client.Models.GenerateContent(ctx, model, content, config)
		if err != nil {
			return nil, err
		}
		answer, err := convertResponse(resp)
		return writtenBy(answer, model), err
	}

	answer, err := g.generateStreamingContent(ctx, model, content, config, opts)
	return writtenBy(answer, model), err
}

func (g *GoogleAI) generateFromMessages(
	ctx context.Context,
	model string,
	messages []llms.MessageContent,
	config *genai.GenerateContentConfig,
	opts *llms.CallOptions,
) (*llms.ContentResponse, error) {
	var systemInstruction *genai.Content
	var contents []*genai.Content

	for _, msg := range withReasoningFor(messages, model) {
		content, err := convertContent(msg)
		if err != nil {
			return nil, err
		}

		if msg.Role == llms.ChatMessageTypeSystem {
			systemInstruction = withSystemParts(systemInstruction, content)
		} else {
			contents = append(contents, content)
		}
	}

	if systemInstruction != nil {
		config.SystemInstruction = systemInstruction
	}
	if reasoning.GeminiUsesThinkingLevel(model) {
		signCurrentTurn(contents)
	}

	if opts.StreamingFunc == nil {
		resp, err := g.client.Models.GenerateContent(ctx, model, contents, config)
		if err != nil {
			return nil, err
		}
		answer, err := convertResponse(resp)
		return writtenBy(answer, model), err
	}

	answer, err := g.generateStreamingContent(ctx, model, contents, config, opts)
	return writtenBy(answer, model), err
}

func withReasoningFor(messages []llms.MessageContent, gemini string) []llms.MessageContent {
	kept := slices.Clone(messages)
	for i := range kept {
		parts := slices.Clone(kept[i].Parts)
		for j, part := range parts {
			switch p := part.(type) {
			case llms.TextContent:
				p.Reasoning = reasoning.ForGemini(p.Reasoning, gemini)
				parts[j] = p
			case llms.ToolCall:
				p.Reasoning = reasoning.ForGemini(p.Reasoning, gemini)
				parts[j] = p
			}
		}
		kept[i].Parts = parts
	}
	return kept
}

func writtenBy(answer *llms.ContentResponse, model string) *llms.ContentResponse {
	if answer == nil {
		return nil
	}
	for _, choice := range answer.Choices {
		choice.Reasoning.WrittenBy(model)
		for i := range choice.ToolCalls {
			choice.ToolCalls[i].Reasoning.WrittenBy(model)
		}
	}
	return answer
}

func endsOnTheModel(messages []llms.MessageContent) bool {
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role == llms.ChatMessageTypeSystem || !carriesAPart(messages[i].Parts) {
			continue
		}
		return messages[i].Role == llms.ChatMessageTypeAI
	}
	return false
}

func carriesAPart(parts []llms.ContentPart) bool {
	for _, part := range parts {
		text, isText := part.(llms.TextContent)
		if !isText || sendsTextPart(text) {
			return true
		}
	}
	return false
}

func sendsTextPart(text llms.TextContent) bool {
	return text.Text != "" || len(extractThoughtSignature(text.Reasoning)) > 0
}

// geminiSignaturePlaceholder is the value Google documents for a function call
// whose history holds no signature, such as one carried over from another model.
const geminiSignaturePlaceholder = "skip_thought_signature_validator"

// signCurrentTurn gives the first function call of each model step in the current
// turn the placeholder when it has no signature.
func signCurrentTurn(contents []*genai.Content) {
	start := -1
	for i, content := range contents {
		if content.Role == RoleUser && slices.ContainsFunc(content.Parts, func(part *genai.Part) bool {
			return part.FunctionResponse == nil
		}) {
			start = i
		}
	}
	for _, content := range contents[start+1:] {
		if content.Role != RoleModel {
			continue
		}
		for _, part := range content.Parts {
			if part.FunctionCall == nil {
				continue
			}
			if len(part.ThoughtSignature) == 0 {
				part.ThoughtSignature = []byte(geminiSignaturePlaceholder)
			}
			break
		}
	}
}

func (g *GoogleAI) generateStreamingContent(
	ctx context.Context,
	model string,
	contents []*genai.Content,
	config *genai.GenerateContentConfig,
	opts *llms.CallOptions,
) (*llms.ContentResponse, error) {
	iter := g.client.Models.GenerateContentStream(ctx, model, contents, config)

	defer streaming.CallWithDone(ctx, opts.StreamingFunc)

	var accumulatedContent strings.Builder
	var accumulatedReasoningContent strings.Builder
	var accumulatedToolCalls []llms.ToolCall
	var thoughtSignature []byte
	var lastUsageMetadata *genai.GenerateContentResponseUsageMetadata
	var lastCandidate *genai.Candidate
	var blockReason *genai.GenerateContentResponsePromptFeedback
	var streamErr error
	var received bool

	for chunk, err := range iter {
		if err != nil {
			streamErr = geminiStreamError(ctx, received, err)
			goto StreamEnd
		}
		received = true
		if chunk == nil {
			streamErr = errors.New("unexpected case: chunk is nil")
			goto StreamEnd
		}

		// Capture usage metadata from each chunk (last one will be the final)
		if chunk.UsageMetadata != nil {
			lastUsageMetadata = chunk.UsageMetadata
		}

		if fb := chunk.PromptFeedback; fb != nil && fb.BlockReason != "" {
			blockReason = fb
		}

		if len(chunk.Candidates) == 0 {
			continue
		}

		candidate := chunk.Candidates[0]
		lastCandidate = candidate
		if candidate.Content == nil {
			continue
		}

		for _, part := range candidate.Content.Parts {
			// Accumulate thought signature from any part
			if len(part.ThoughtSignature) > 0 {
				thoughtSignature = part.ThoughtSignature
			}

			if len(part.Text) > 0 {
				if part.Thought {
					accumulatedReasoningContent.WriteString(part.Text)
					chunk := streaming.Chunk{
						Type: streaming.ChunkTypeReasoning,
						Reasoning: &reasoning.ContentReasoning{
							Content:   part.Text,
							Signature: thoughtSignature, // Include signature if available
						},
					}
					if err := opts.StreamingFunc(ctx, chunk); err != nil {
						streamErr = err
						goto StreamEnd
					}
				} else {
					accumulatedContent.WriteString(part.Text)
					if err := streaming.CallWithText(ctx, opts.StreamingFunc, part.Text); err != nil {
						streamErr = err
						goto StreamEnd
					}
				}
			}

			if part.FunctionCall != nil {
				b, _ := json.Marshal(part.FunctionCall.Args)
				toolCall := llms.ToolCall{
					ID: ensureFunctionCallID(part.FunctionCall.ID),
					FunctionCall: &llms.FunctionCall{
						Name:      part.FunctionCall.Name,
						Arguments: string(b),
					},
				}
				accumulatedToolCalls = append(accumulatedToolCalls, toolCall)
			}
		}
	}

StreamEnd:
	// Distribute Reasoning according to the rules:
	// - If there are ToolCalls, attach Reasoning ONLY to the first one
	// - If there are no ToolCalls, attach Reasoning to ContentChoice
	var choiceReasoning *reasoning.ContentReasoning
	if len(accumulatedToolCalls) > 0 {
		// Add reasoning to the first tool call
		if accumulatedReasoningContent.Len() > 0 || len(thoughtSignature) > 0 {
			accumulatedToolCalls[0].Reasoning = &reasoning.ContentReasoning{
				Content:   accumulatedReasoningContent.String(),
				Signature: thoughtSignature,
			}
		}
	} else {
		// Add reasoning to the content choice
		if accumulatedReasoningContent.Len() > 0 || len(thoughtSignature) > 0 {
			choiceReasoning = &reasoning.ContentReasoning{
				Content:   accumulatedReasoningContent.String(),
				Signature: thoughtSignature,
			}
		}
	}

	// Build metadata from accumulated usage information
	metadata := make(map[string]any)
	if lastCandidate != nil {
		metadata[CITATIONS] = lastCandidate.CitationMetadata
		metadata[SAFETY] = lastCandidate.SafetyRatings
	}

	applyGeminiUsage(metadata, lastUsageMetadata)

	// Carry the finish reason so structured-output validation runs on a normal
	// STOP (an empty reason would make the validator skip a streamed choice).
	var stopReason string
	if lastCandidate != nil {
		stopReason = string(lastCandidate.FinishReason)
	}

	resp := &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{
			Content:        accumulatedContent.String(),
			Reasoning:      choiceReasoning,
			ToolCalls:      accumulatedToolCalls,
			StopReason:     stopReason,
			Truncated:      llms.IsTruncated(stopReason),
			GenerationInfo: metadata,
		}},
	}
	if streamErr != nil {
		return resp, streamErr
	}
	endErr := geminiStreamEndError(ctx, lastCandidate, blockReason)
	if err := checkEmptyStream(lastCandidate, blockReason, resp.Choices[0]); err != nil {
		if endErr != nil {
			return resp, fmt.Errorf("%w: %w", err, endErr)
		}
		return resp, err
	}
	return resp, endErr
}

func geminiStreamEndError(
	ctx context.Context, last *genai.Candidate, blocked *genai.GenerateContentResponsePromptFeedback,
) error {
	if blocked != nil || (last != nil && last.FinishReason != "" && last.FinishReason != genai.FinishReasonUnspecified) {
		return nil
	}
	return streamend.Incomplete(ctx, nil)
}

func geminiStreamError(ctx context.Context, received bool, err error) error {
	wrapped := fmt.Errorf("error generating content: %w", err)
	var cutEvent *json.SyntaxError
	if !received && !errors.As(err, &cutEvent) {
		if ctxErr := ctx.Err(); ctxErr != nil && !errors.Is(err, ctxErr) {
			return fmt.Errorf("%w: %w", wrapped, ctxErr)
		}
		return wrapped
	}
	var apiErr genai.APIError
	if errors.As(err, &apiErr) {
		return fmt.Errorf("%w: %w", llms.ErrStreamFailed, wrapped)
	}
	return streamend.Incomplete(ctx, wrapped)
}

func convertResponse(resp *genai.GenerateContentResponse) (*llms.ContentResponse, error) {
	if len(resp.Candidates) == 0 {
		if err := blockedPromptError(resp.PromptFeedback); err != nil {
			return nil, err
		}
		return nil, ErrNoContentInResponse
	}

	var choices []*llms.ContentChoice

	for _, candidate := range resp.Candidates {
		var content, thinking strings.Builder
		var toolCalls []llms.ToolCall
		var thoughtSignature []byte
		var firstFunctionCallIdx = -1

		if candidate.Content != nil {
			for idx, part := range candidate.Content.Parts {
				if len(part.Text) > 0 {
					// Check if this is thinking content
					if part.Thought {
						thinking.WriteString(part.Text)
					} else {
						content.WriteString(part.Text)
					}
				}

				// Collect thought signature from any part (typically from first function call or last text part)
				if len(part.ThoughtSignature) > 0 {
					thoughtSignature = part.ThoughtSignature
				}

				if part.FunctionCall != nil {
					b, err := json.Marshal(part.FunctionCall.Args)
					if err != nil {
						return nil, err
					}
					toolCall := llms.ToolCall{
						ID: ensureFunctionCallID(part.FunctionCall.ID),
						FunctionCall: &llms.FunctionCall{
							Name:      part.FunctionCall.Name,
							Arguments: string(b),
						},
					}

					// Track index of first function call
					if firstFunctionCallIdx == -1 {
						firstFunctionCallIdx = idx
					}

					toolCalls = append(toolCalls, toolCall)
				}
			}
		}

		// Distribute Reasoning according to the rules:
		// - If there are ToolCalls, attach Reasoning ONLY to the first one
		// - If there are no ToolCalls, attach Reasoning to ContentChoice
		var choiceReasoning *reasoning.ContentReasoning
		if len(toolCalls) > 0 {
			// Add reasoning to the first tool call
			if thinking.Len() > 0 || len(thoughtSignature) > 0 {
				toolCalls[0].Reasoning = &reasoning.ContentReasoning{
					Content:   thinking.String(),
					Signature: thoughtSignature,
				}
			}
		} else {
			// Add reasoning to the content choice
			if thinking.Len() > 0 || len(thoughtSignature) > 0 {
				choiceReasoning = &reasoning.ContentReasoning{
					Content:   thinking.String(),
					Signature: thoughtSignature,
				}
			}
		}

		metadata := make(map[string]any)
		metadata[CITATIONS] = candidate.CitationMetadata
		metadata[SAFETY] = candidate.SafetyRatings

		applyGeminiUsage(metadata, resp.UsageMetadata)

		choices = append(choices, &llms.ContentChoice{
			Content:        content.String(),
			Reasoning:      choiceReasoning,
			StopReason:     string(candidate.FinishReason),
			Truncated:      llms.IsTruncated(string(candidate.FinishReason)),
			GenerationInfo: metadata,
			ToolCalls:      toolCalls,
		})
	}

	return &llms.ContentResponse{Choices: choices}, nil
}

func applyGeminiUsage(metadata map[string]any, usage *genai.GenerateContentResponseUsageMetadata) {
	if usage == nil {
		return
	}
	output := int(usage.CandidatesTokenCount + usage.ThoughtsTokenCount)
	metadata["input_tokens"] = int(usage.PromptTokenCount)
	metadata["output_tokens"] = output
	metadata["total_tokens"] = int(usage.TotalTokenCount)
	metadata["PromptTokens"] = int(usage.PromptTokenCount)
	metadata["CompletionTokens"] = output
	metadata["TotalTokens"] = int(usage.TotalTokenCount)
	metadata["ReasoningTokens"] = int(usage.ThoughtsTokenCount)
	metadata["PromptCachedTokens"] = int(usage.CachedContentTokenCount)
	metadata["CacheReadInputTokens"] = int(usage.CachedContentTokenCount)
	metadata["CacheCreationInputTokens"] = 0
}

func convertParts(parts []llms.ContentPart) ([]*genai.Part, error) {
	convertedParts := make([]*genai.Part, 0, len(parts))

	// Pre-scan to detect signature placement strategy:
	// If we have tool calls with signatures, we should NOT add signature to empty TextContent
	// This prevents duplicate signatures in a single message.
	hasToolCallWithSignature := false
	for _, part := range parts {
		if tc, ok := part.(llms.ToolCall); ok {
			if tc.Reasoning != nil && len(tc.Reasoning.Signature) > 0 {
				hasToolCallWithSignature = true
				break
			}
		}
	}

	for _, part := range parts {
		var genaiPart *genai.Part

		switch p := part.(type) {
		case llms.TextContent:
			if !sendsTextPart(p) {
				continue
			}

			// Optimization: skip empty text parts that only carry signature
			// when we already have tool call with signature.
			// This prevents duplicate signatures in the same message.
			if p.Text == "" && hasToolCallWithSignature && p.Reasoning != nil {
				// Skip this part - signature will be in tool call
				continue
			}

			genaiPart = &genai.Part{
				Text:             p.Text,
				ThoughtSignature: extractThoughtSignature(p.Reasoning),
			}

		case llms.BinaryContent:
			genaiPart = &genai.Part{
				InlineData: &genai.Blob{
					MIMEType: p.MIMEType,
					Data:     p.Data,
				},
			}

		case llms.ImageURLContent:
			typ, data, err := imageutil.DownloadImageData(p.URL)
			if err != nil {
				return nil, err
			}
			// The download names only the image subtype, such as "png".
			genaiPart = &genai.Part{
				InlineData: &genai.Blob{
					MIMEType: "image/" + typ,
					Data:     data,
				},
			}

		case llms.ToolCall:
			fc := p.FunctionCall
			argsMap, err := toolcall.Decode(fc.Arguments)
			if err != nil {
				return nil, err
			}
			genaiPart = &genai.Part{
				FunctionCall: &genai.FunctionCall{
					ID:   cleanFunctionCallID(p.ID),
					Name: fc.Name,
					Args: argsMap,
				},
				ThoughtSignature: extractThoughtSignature(p.Reasoning),
			}

		case llms.ToolCallResponse:
			genaiPart = &genai.Part{
				FunctionResponse: &genai.FunctionResponse{
					ID:   cleanFunctionCallID(p.ToolCallID),
					Name: p.Name,
					Response: map[string]any{
						"response": p.Content,
					},
				},
			}

		default:
			return nil, fmt.Errorf("unsupported content part type: %T", part)
		}

		convertedParts = append(convertedParts, genaiPart)
	}

	return convertedParts, nil
}

func convertContent(content llms.MessageContent) (*genai.Content, error) {
	parts, err := convertParts(content.Parts)
	if err != nil {
		return nil, err
	}

	var role string
	switch content.Role {
	case llms.ChatMessageTypeSystem:
		role = RoleSystem
	case llms.ChatMessageTypeAI:
		role = RoleModel
	case llms.ChatMessageTypeHuman:
		role = RoleUser
	case llms.ChatMessageTypeGeneric:
		role = RoleUser
	case llms.ChatMessageTypeTool:
		role = RoleUser
	case llms.ChatMessageTypeFunction:
		fallthrough
	default:
		return nil, fmt.Errorf("role %v not supported", content.Role)
	}

	return &genai.Content{
		Parts: parts,
		Role:  role,
	}, nil
}

func withSystemParts(instruction, system *genai.Content) *genai.Content {
	if instruction == nil {
		return system
	}
	instruction.Parts = append(instruction.Parts, system.Parts...)
	return instruction
}

func googleToolConfig(choice any) *genai.ToolConfig {
	var (
		mode    genai.FunctionCallingConfigMode
		allowed []string
	)
	switch kind, name := llms.ClassifyToolChoice(choice); kind {
	case llms.ToolChoiceNamed:
		mode, allowed = genai.FunctionCallingConfigModeAny, []string{name}
	case llms.ToolChoiceAny:
		mode = genai.FunctionCallingConfigModeAny
	case llms.ToolChoiceAuto:
		mode = genai.FunctionCallingConfigModeAuto
	case llms.ToolChoiceNone:
		mode = genai.FunctionCallingConfigModeNone
	case llms.ToolChoiceUnset:
		return nil
	}
	return &genai.ToolConfig{
		FunctionCallingConfig: &genai.FunctionCallingConfig{
			Mode:                 mode,
			AllowedFunctionNames: allowed,
		},
	}
}

func convertTools(tools []llms.Tool) ([]*genai.Tool, error) {
	if len(tools) == 0 {
		return nil, nil
	}

	var functionDeclarations []*genai.FunctionDeclaration

	for i, tool := range tools {
		if tool.Type != "function" {
			return nil, fmt.Errorf("tool [%d]: unsupported type %q, want 'function'", i, tool.Type)
		}

		genaiFuncDecl := &genai.FunctionDeclaration{
			Name:        tool.Function.Name,
			Description: tool.Function.Description,
		}

		schema, err := convertToSchema(toolcall.Schema(tool.Function.Parameters), true, i, "")
		if err != nil {
			return nil, err
		}
		// A schema that declares no properties is a function without
		// arguments, which goes out as a declaration without parameters.
		if len(schema.Properties) > 0 {
			genaiFuncDecl.Parameters = schema
		}

		functionDeclarations = append(functionDeclarations, genaiFuncDecl)
	}

	return []*genai.Tool{{
		FunctionDeclarations: functionDeclarations,
	}}, nil
}

func convertMaps(i any) (any, error) {
	var err error
	switch v := i.(type) {
	case map[any]any:
		m := make(map[string]any)
		for key, val := range v {
			sKey, ok := key.(string)
			if !ok {
				return v, nil
			}
			m[sKey], err = convertMaps(val)
			if err != nil {
				return nil, err
			}
		}
		return m, nil
	case []any:
		s := make([]any, len(v))
		for idx, val := range v {
			s[idx], err = convertMaps(val)
			if err != nil {
				s[idx] = val
			}
		}
		return s, nil
	default:
		d, err := json.Marshal(i)
		if err != nil {
			return i, err
		}
		var m any
		if err := json.Unmarshal(d, &m); err != nil {
			return i, err
		}
		return m, nil
	}
}

func convertToSchema(e any, topLevel bool, toolIndex int, propertyPath string) (*genai.Schema, error) {
	e, err := convertMaps(e)
	if err != nil {
		return nil, err
	}
	schema := &genai.Schema{}

	eMap, ok := e.(map[string]any)
	if !ok {
		if propertyPath != "" {
			return nil, fmt.Errorf("tool [%d], property [%s]: unsupported type %T of Parameters", toolIndex, propertyPath, e)
		}
		return nil, fmt.Errorf("tool [%d]: unsupported type %T of Parameters", toolIndex, e)
	}

	if ty, ok := eMap["type"]; ok {
		tyString, ok := ty.(string)
		if !ok {
			if propertyPath != "" {
				return nil, fmt.Errorf("tool [%d], property [%s]: expected string for type", toolIndex, propertyPath)
			}
			return nil, fmt.Errorf("tool [%d]: expected string for type", toolIndex)
		}
		schema.Type = convertToolSchemaType(tyString)

		if topLevel && schema.Type != genai.TypeObject {
			return nil, fmt.Errorf("tool [%d]: top-level schema must be an object", toolIndex)
		}
	}

	if properties, ok := eMap["properties"]; ok {
		paramProperties, ok := properties.(map[string]any)
		if !ok {
			if propertyPath != "" {
				return nil, fmt.Errorf("tool [%d], property [%s]: expected map[string]any for properties", toolIndex, propertyPath)
			}
			return nil, fmt.Errorf("tool [%d]: expected map[string]any for properties", toolIndex)
		}
		schema.Properties = make(map[string]*genai.Schema)
		for propName, propValue := range paramProperties {
			// Build nested path for better error messages
			nestedPath := propName
			if propertyPath != "" {
				nestedPath = propertyPath + "." + propName
			}

			recSchema, err := convertToSchema(propValue, false, toolIndex, nestedPath)
			if err != nil {
				return nil, err
			}
			schema.Properties[propName] = recSchema
		}
	}

	if items, ok := eMap["items"]; ok {
		if schema.Type == genai.TypeArray {
			// Build items path for better error messages
			itemsPath := propertyPath + "[]"
			itemsSchema, err := convertToSchema(items, false, toolIndex, itemsPath)
			if err != nil {
				return nil, err
			}
			schema.Items = itemsSchema
		} else {
			// items field present but type is not array
			itemsSchema, err := convertToSchema(items, false, toolIndex, propertyPath)
			if err != nil {
				return nil, err
			}
			schema.Items = itemsSchema
		}
	} else if schema.Type == genai.TypeArray {
		if propertyPath != "" {
			return nil, fmt.Errorf("tool [%d], property [%s]: array schema must have items", toolIndex, propertyPath)
		}
		return nil, fmt.Errorf("tool [%d]: array schema must have items", toolIndex)
	}

	if description, ok := eMap["description"]; ok {
		descString, ok := description.(string)
		if !ok {
			if propertyPath != "" {
				return nil, fmt.Errorf("tool [%d], property [%s]: expected string for description", toolIndex, propertyPath)
			}
			return nil, fmt.Errorf("tool [%d]: expected string for description", toolIndex)
		}
		schema.Description = descString
	}

	if nullable, ok := eMap["nullable"]; ok {
		nullableBool, ok := nullable.(bool)
		if !ok {
			if propertyPath != "" {
				return nil, fmt.Errorf("tool [%d], property [%s]: expected bool for nullable", toolIndex, propertyPath)
			}
			return nil, fmt.Errorf("tool [%d]: expected bool for nullable", toolIndex)
		}
		schema.Nullable = &nullableBool
	}

	if enum, ok := eMap["enum"]; ok {
		enumSlice, err := convertToSliceOfStrings(enum, toolIndex, propertyPath)
		if err != nil {
			return nil, err
		}
		schema.Enum = enumSlice
	}

	if required, ok := eMap["required"]; ok {
		requiredSlice, err := convertToSliceOfStrings(required, toolIndex, propertyPath)
		if err != nil {
			return nil, err
		}
		schema.Required = requiredSlice
	}

	if topLevel && len(schema.Properties) == 0 && len(schema.Required) > 0 {
		// A top-level schema that requires arguments must declare them
		return nil, fmt.Errorf("tool [%d]: expected to find a map of properties", toolIndex)
	}

	return schema, nil
}

func convertToSliceOfStrings(e any, toolIndex int, propertyPath string) ([]string, error) {
	if rs, ok := e.([]string); ok {
		return rs, nil
	}

	ri, ok := e.([]interface{})
	if !ok {
		if propertyPath != "" {
			return nil, fmt.Errorf("tool [%d], property [%s]: expected []string or []interface{} for slice", toolIndex, propertyPath)
		}
		return nil, fmt.Errorf("tool [%d]: expected []string or []interface{} for slice", toolIndex)
	}
	rs := make([]string, 0, len(ri))
	for _, r := range ri {
		rString, ok := r.(string)
		if !ok {
			if propertyPath != "" {
				return nil, fmt.Errorf("tool [%d], property [%s]: expected string element in slice", toolIndex, propertyPath)
			}
			return nil, fmt.Errorf("tool [%d]: expected string element in slice", toolIndex)
		}
		rs = append(rs, rString)
	}
	return rs, nil
}

func convertToolSchemaType(ty string) genai.Type {
	switch ty {
	case "object":
		return genai.TypeObject
	case "string":
		return genai.TypeString
	case "number":
		return genai.TypeNumber
	case "integer":
		return genai.TypeInteger
	case "boolean":
		return genai.TypeBoolean
	case "array":
		return genai.TypeArray
	default:
		return genai.TypeUnspecified
	}
}

func showContent(w io.Writer, cs []*genai.Content) {
	fmt.Fprintf(w, "Content (len=%v)\n", len(cs))
	for i, c := range cs {
		fmt.Fprintf(w, "[%d]: Role=%s\n", i, c.Role)
		for j, p := range c.Parts {
			fmt.Fprintf(w, "  Parts[%v]: ", j)
			switch {
			case len(p.Text) > 0:
				fmt.Fprintf(w, "Text %q\n", p.Text)
			case p.InlineData != nil:
				fmt.Fprintf(w, "Blob MIME=%q, size=%d\n", p.InlineData.MIMEType, len(p.InlineData.Data))
			case p.FunctionCall != nil:
				fmt.Fprintf(w, "FunctionCall ID=%v Name=%v, Args=%v\n",
					p.FunctionCall.ID, p.FunctionCall.Name, p.FunctionCall.Args)
			case p.FunctionResponse != nil:
				fmt.Fprintf(w, "FunctionResponse ID=%v Name=%v Response=%v\n",
					p.FunctionResponse.ID, p.FunctionResponse.Name, p.FunctionResponse.Response)
			default:
				fmt.Fprintf(w, "unknown part type\n")
			}
		}
	}
}

func convertHarmBlockThreshold(threshold HarmBlockThreshold) genai.HarmBlockThreshold {
	switch threshold {
	case HarmBlockUnspecified:
		return genai.HarmBlockThresholdUnspecified
	case HarmBlockLowAndAbove:
		return genai.HarmBlockThresholdBlockLowAndAbove
	case HarmBlockMediumAndAbove:
		return genai.HarmBlockThresholdBlockMediumAndAbove
	case HarmBlockOnlyHigh:
		return genai.HarmBlockThresholdBlockOnlyHigh
	case HarmBlockNone:
		return genai.HarmBlockThresholdBlockNone
	default:
		return genai.HarmBlockThresholdBlockOnlyHigh // Safe default
	}
}

func getStringPointer(s string) *string {
	return &s
}

func getIntPointer(i int) *int {
	return &i
}

func getFloatPointer(f float64) *float64 {
	return &f
}

func newGenerationConfig(opts llms.CallOptions) *genai.GenerateContentConfig {
	return &genai.GenerateContentConfig{
		CandidateCount:   convertToInt32(opts.CandidateCount),
		MaxOutputTokens:  convertToInt32(opts.MaxTokens),
		Temperature:      convertToFloat32Pointer(opts.Temperature),
		TopP:             convertToFloat32Pointer(opts.TopP),
		TopK:             convertIntToFloat32Pointer(opts.TopK),
		StopSequences:    opts.StopWords,
		Seed:             convertToInt32Pointer(opts.Seed),
		FrequencyPenalty: convertToFloat32Pointer(opts.FrequencyPenalty),
		PresencePenalty:  convertToFloat32Pointer(opts.PresencePenalty),
	}
}

func dropWhatTheModelDoesNotTake(
	warn *llms.Warnings, model string, opts llms.CallOptions, config *genai.GenerateContentConfig, vertex bool,
) {
	if !reasoning.GeminiTakesNoPenalties(model, vertex) {
		return
	}
	reason := "the Gemini API does not support it on this model"
	if vertex {
		reason = "Vertex AI rejects it on this model"
	}
	if reasoning.GeminiTakesNoCandidatesOrPenalties(model) {
		if config.CandidateCount > 1 {
			warn.Add(llms.Warning{
				Kind: llms.WarningDrop, Option: "WithCandidateCount", Model: model,
				Asked: strconv.Itoa(int(config.CandidateCount)), Reason: reason,
			})
		}
		config.CandidateCount = 0
	}
	for _, penalty := range []struct {
		option string
		asked  *float64
	}{{"WithFrequencyPenalty", opts.FrequencyPenalty}, {"WithPresencePenalty", opts.PresencePenalty}} {
		if penalty.asked != nil && *penalty.asked != 0 {
			warn.AddFloatChange(penalty.option, model, reason, penalty.asked, nil)
		}
	}
	config.FrequencyPenalty, config.PresencePenalty = nil, nil
}

func clampNonStreamingOutputLimit(
	warn *llms.Warnings, model string, opts llms.CallOptions, config *genai.GenerateContentConfig,
) {
	if opts.StreamingFunc != nil {
		return
	}
	limit := reasoning.GeminiNonStreamingOutputLimit(model)
	if limit <= 0 || int(config.MaxOutputTokens) <= limit {
		return
	}
	asked := opts.GetMaxTokens()
	config.MaxOutputTokens = int32(limit)
	warn.Add(llms.Warning{
		Kind: llms.WarningClamp, Option: "WithMaxTokens", Model: model,
		Asked:  strconv.Itoa(asked),
		Sent:   strconv.Itoa(limit),
		Reason: "a non-streaming call to this model accepts at most " + strconv.Itoa(limit) + " output tokens",
	})
}

func convertToFloat32Pointer(f *float64) *float32 {
	if f == nil {
		return nil
	}

	f32 := float32(*f)
	return &f32
}

func convertToInt32Pointer(i *int) *int32 {
	if i == nil {
		return nil
	}

	i32 := numutil.SaturateInt32(*i)
	return &i32
}

func convertToInt32(i *int) int32 {
	if i == nil {
		return 0
	}

	return numutil.SaturateInt32(*i)
}

func convertIntToFloat32Pointer(i *int) *float32 {
	if i == nil {
		return nil
	}

	f32 := float32(*i)
	return &f32
}

// resolveThinkingConfig builds the Gemini thinking config for the reasoning mode.
// Off forces budget 0 on models that disable that way, since omitting would not
// disable a default-on model; a model whose thinking cannot be disabled returns a
// typed error before the request.
func resolveThinkingConfig(model string, cfg *llms.ReasoningConfig, maxTokens int) (*genai.ThinkingConfig, error) {
	switch cfg.ResolveMode() {
	case llms.ReasoningOn:
		if !reasoning.GeminiSupportsThinking(model) {
			return nil, nil
		}
		if cfg.DelegatesDepth() {
			return adaptiveThinkingConfig(model), nil
		}
		if reasoning.GeminiTogglesThinkingByLevel(model) {
			return &genai.ThinkingConfig{ThinkingLevel: genai.ThinkingLevelHigh, IncludeThoughts: true}, nil
		}
		// An effort with no explicit token budget maps to the qualitative
		// thinking_level on Gemini 3.x (its native control, where thinking_budget is
		// deprecated); an explicit budget or a 2.5 model still uses thinking_budget.
		if (cfg.Tokens <= 0 || reasoning.GeminiTakesNoThinkingBudget(model)) && reasoning.GeminiUsesThinkingLevel(model) {
			if levels := reasoning.GeminiThinkingLevels(model); levels != nil && len(levels) == 0 {
				return &genai.ThinkingConfig{IncludeThoughts: true}, nil
			}
			if level := thinkingLevelForEffort(model, cfg.GetEffort(maxTokens)); level != "" {
				return &genai.ThinkingConfig{ThinkingLevel: level, IncludeThoughts: true}, nil
			}
		}
		if budget := geminiBudgetInRange(model, cfg.GetTokens(maxTokens)); budget > 0 {
			return &genai.ThinkingConfig{ThinkingBudget: &budget, IncludeThoughts: true}, nil
		}
		return nil, &reasoning.ErrEffortHasNoBudget{Model: model, Effort: string(cfg.GetEffort(maxTokens))}
	case llms.ReasoningOff:
		off := reasoning.ResolveOff(model, reasoning.ProviderGoogleAI)
		if off == reasoning.OffUnsupported {
			return nil, &reasoning.ErrReasoningOffUnsupported{Model: model}
		}
		return offThinkingConfig(off), nil
	}
	return nil, nil
}

func offThinkingConfig(off reasoning.OffWire) *genai.ThinkingConfig {
	switch off { //nolint:exhaustive // only the Google wires carry a disable
	case reasoning.OffZeroBudget:
		zero := int32(0)
		return &genai.ThinkingConfig{ThinkingBudget: &zero}
	case reasoning.OffMinimalLevel:
		return &genai.ThinkingConfig{ThinkingLevel: genai.ThinkingLevelMinimal}
	}
	return nil
}

const geminiDynamicBudget = -1

func adaptiveThinkingConfig(model string) *genai.ThinkingConfig {
	if reasoning.GeminiUsesThinkingLevel(model) || reasoning.GeminiTogglesThinkingByLevel(model) {
		return &genai.ThinkingConfig{IncludeThoughts: true}
	}
	dynamic := int32(geminiDynamicBudget)
	return &genai.ThinkingConfig{ThinkingBudget: &dynamic, IncludeThoughts: true}
}

func geminiBudgetInRange(model string, budget int) int32 {
	minimum, maximum, known := reasoning.GeminiBudgetRange(model)
	if !known || budget <= 0 {
		return int32(budget)
	}
	return int32(min(max(budget, minimum), maximum))
}

// blockedPromptError reports a prompt that the prompt feedback names as blocked,
// or nil when nothing was blocked.
func blockedPromptError(feedback *genai.GenerateContentResponsePromptFeedback) error {
	if feedback == nil || feedback.BlockReason == "" {
		return nil
	}
	message := "the model returned no candidates: the prompt was blocked (" + string(feedback.BlockReason) + ")"
	if feedback.BlockReasonMessage != "" {
		message += ": " + feedback.BlockReasonMessage
	}
	return &llms.Error{
		Code:     llms.ErrCodeContentFilter,
		Message:  message,
		Provider: providerGoogleAI,
	}
}

func checkEmptyStream(
	lastCandidate *genai.Candidate,
	blockReason *genai.GenerateContentResponsePromptFeedback,
	choice *llms.ContentChoice,
) error {
	if lastCandidate != nil {
		return nil
	}
	if choice.Content != "" || len(choice.ToolCalls) > 0 {
		return nil
	}
	if err := blockedPromptError(blockReason); err != nil {
		return err
	}
	return ErrNoContentInResponse
}

// thinkingLevelForEffort maps a reasoning effort to a Gemini thinking_level.
func thinkingLevelForEffort(model string, effort llms.ReasoningEffort) genai.ThinkingLevel {
	level := levelForEffort(model, effort)
	levels := reasoning.GeminiThinkingLevels(model)
	if level == "" || len(levels) == 0 || slices.Contains(levels, strings.ToLower(string(level))) {
		return level
	}
	accepted := genai.ThinkingLevel(strings.ToUpper(levels[0]))
	for _, candidate := range levels {
		if geminiLevelRank[strings.ToUpper(candidate)] <= geminiLevelRank[string(level)] {
			accepted = genai.ThinkingLevel(strings.ToUpper(candidate))
		}
	}
	return accepted
}

const geminiThinkingLevelXHigh genai.ThinkingLevel = "XHIGH"

var geminiLevelRank = map[string]int{
	string(genai.ThinkingLevelMinimal): 0,
	string(genai.ThinkingLevelLow):     1,
	string(genai.ThinkingLevelMedium):  2,
	string(genai.ThinkingLevelHigh):    3,
	string(geminiThinkingLevelXHigh):   4,
}

func levelForEffort(model string, effort llms.ReasoningEffort) genai.ThinkingLevel {
	switch effort {
	case llms.ReasoningMinimal:
		if reasoning.GeminiAcceptsMinimalLevel(model) {
			return genai.ThinkingLevelMinimal
		}
		return genai.ThinkingLevelLow
	case llms.ReasoningLow:
		return genai.ThinkingLevelLow
	case llms.ReasoningMedium:
		return genai.ThinkingLevelMedium
	case llms.ReasoningHigh:
		return genai.ThinkingLevelHigh
	case llms.ReasoningXHigh, llms.ReasoningMax:
		if slices.Contains(reasoning.GeminiThinkingLevels(model), "xhigh") {
			return geminiThinkingLevelXHigh
		}
		return genai.ThinkingLevelHigh
	default:
		return ""
	}
}
