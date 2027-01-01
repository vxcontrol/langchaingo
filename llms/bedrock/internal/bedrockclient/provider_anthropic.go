package bedrockclient

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/vxcontrol/langchaingo/internal/toolcall"
	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
	"github.com/vxcontrol/langchaingo/llms/streaming"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
)

// Ref: https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-anthropic-claude-messages.html
// Also: https://docs.anthropic.com/claude/reference/messages_post

// anthropicBinGenerationInputSource is the source of the content.
type anthropicBinGenerationInputSource struct {
	// The type of the source. Required
	// One of: "base64"
	Type string `json:"type"`
	// The MIME type of the source. Required
	MediaType string `json:"media_type"`
	// The data of the source. Required
	// For example if type is "base64" then data is a base64 encoded string
	Data string `json:"data"`
}

// anthropicTextGenerationInputContent is a single message in the input.
type anthropicTextGenerationInputContent struct {
	// The type of the content. Required.
	// One of: "text", "image", "tool_use", "tool_result", "thinking"
	Type string `json:"type"`
	// The source of the content. Required if type is "image"
	Source *anthropicBinGenerationInputSource `json:"source,omitempty"`
	// The text content. Required if type is "text"
	Text string `json:"text,omitempty"`
	// Tool use fields
	ID    string         `json:"id,omitempty"`
	Name  string         `json:"name,omitempty"`
	Input map[string]any `json:"input,omitempty"`
	// Tool result fields
	ToolUseID string `json:"tool_use_id,omitempty"`
	Content   string `json:"content,omitempty"`
	// Thinking fields
	Thinking  string `json:"thinking,omitempty"`
	Signature string `json:"signature,omitempty"`
	Data      string `json:"data,omitempty"`
	// Cache control for prompt caching (Bedrock supports Anthropic cache_control format)
	CacheControl *anthropicCacheControl `json:"cache_control,omitempty"`
}

func (c anthropicTextGenerationInputContent) MarshalJSON() ([]byte, error) {
	type alias anthropicTextGenerationInputContent
	switch {
	case c.Type == "thinking" && c.Thinking == "":
		return json.Marshal(struct {
			Type      string `json:"type"`
			Thinking  string `json:"thinking"`
			Signature string `json:"signature,omitempty"`
		}{Type: c.Type, Signature: c.Signature})
	case c.Type == AnthropicMessageTypeToolUse && len(c.Input) == 0:
		return json.Marshal(struct {
			alias
			Input map[string]any `json:"input"`
		}{alias: alias(c), Input: map[string]any{}})
	}
	return json.Marshal(alias(c))
}

type anthropicCacheControl struct {
	Type string `json:"type"`
	TTL  string `json:"ttl,omitempty"`
}

type anthropicTextGenerationInputMessage struct {
	// The role of the message. Required
	// One of: ["user", "assistant"]
	// For system prompt, use the system field in the input
	Role string `json:"role"`
	// The content of the message. Required
	Content []anthropicTextGenerationInputContent `json:"content"`
}

// anthropicTextGenerationInput is the input to the model.
type anthropicTextGenerationInput struct {
	// The version of the model to use. Required
	AnthropicVersion string `json:"anthropic_version"`
	// The maximum number of tokens to generate per result. Required
	MaxTokens int `json:"max_tokens"`
	// The system prompt to use. Optional
	// Can be string or []anthropicTextGenerationInputContent for caching support
	System any `json:"system,omitempty"`
	// The messages to use. Required
	Messages []*anthropicTextGenerationInputMessage `json:"messages"`
	// The amount of randomness injected into the response. Optional, default = 1
	Temperature *float64 `json:"temperature,omitempty"`
	// The probability mass from which tokens are sampled. Optional
	TopP float64 `json:"top_p,omitempty"`
	// Only sample from the top K options for each subsequent token.
	// Use top_k to remove long tail low probability responses. Optional
	TopK int `json:"top_k,omitempty"`
	// Sequences that will cause the model to stop generating tokens. Optional
	StopSequences []string `json:"stop_sequences,omitempty"`
	// Tools available for the model to use. Optional
	Tools      []anthropicTool `json:"tools,omitempty"`
	ToolChoice any             `json:"tool_choice,omitempty"`
	// Thinking configuration for reasoning models. Optional
	Thinking *anthropicThinkingPayload `json:"thinking,omitempty"`
	// OutputConfig carries the adaptive-thinking effort. It is a top-level
	// sibling of "thinking" in the Messages request body. Optional
	OutputConfig *anthropicOutputConfig `json:"output_config,omitempty"`
}

type anthropicTool struct {
	Name         string                 `json:"name"`
	Description  string                 `json:"description,omitempty"`
	InputSchema  any                    `json:"input_schema,omitempty"`
	CacheControl *anthropicCacheControl `json:"cache_control,omitempty"`
}

type anthropicThinkingPayload struct {
	Type         string `json:"type"`
	BudgetTokens int    `json:"budget_tokens,omitempty"`
	// Display keeps adaptive reasoning text visible ("summarized"); Opus 4.7+
	// otherwise omits it by default.
	Display string `json:"display,omitempty"`
}

type anthropicOutputConfig struct {
	Effort string                 `json:"effort,omitempty"`
	Format *anthropicOutputFormat `json:"format,omitempty"`
}

// anthropicOutputFormat carries a structured-output JSON Schema for the legacy
// InvokeModel Anthropic payload, mirroring first-party output_config.format.
type anthropicOutputFormat struct {
	Type   string          `json:"type"` // "json_schema"
	Schema json.RawMessage `json:"schema,omitempty"`
}

// anthropicTextGenerationOutput is the generated output.
type anthropicTextGenerationOutput struct {
	// Type of the content.
	// For messages, it is "message"
	Type string `json:"type"`
	// Conversational role of the generated message.
	// This will always be "assistant".
	Role string `json:"role"`
	// This is an array of content blocks, each of which has a type that determines its shape.
	Content []anthropicContentBlock `json:"content"`
	// The reason for the completion of the generation.
	StopReason string `json:"stop_reason"`
	// Which custom stop sequence was matched, if any.
	StopSequence string                `json:"stop_sequence"`
	StopDetails  *anthropicStopDetails `json:"stop_details,omitempty"`
	Usage        anthropicUsage        `json:"usage"`
}

type anthropicStopDetails struct {
	Category    string `json:"category,omitempty"`
	Explanation string `json:"explanation,omitempty"`
}

type anthropicUsage struct {
	InputTokens              int32 `json:"input_tokens"`
	OutputTokens             int32 `json:"output_tokens"`
	CacheCreationInputTokens int32 `json:"cache_creation_input_tokens,omitempty"`
	CacheReadInputTokens     int32 `json:"cache_read_input_tokens,omitempty"`
	CacheCreation            struct {
		Ephemeral5mInputTokens int32 `json:"ephemeral_5m_input_tokens,omitempty"`
		Ephemeral1hInputTokens int32 `json:"ephemeral_1h_input_tokens,omitempty"`
	} `json:"cache_creation,omitempty"`
	OutputTokensDetails struct {
		ThinkingTokens int32 `json:"thinking_tokens,omitempty"`
	} `json:"output_tokens_details,omitempty"`
}

type anthropicContentBlock struct {
	Type      string         `json:"type"`
	Text      string         `json:"text,omitempty"`
	ID        string         `json:"id,omitempty"`
	Name      string         `json:"name,omitempty"`
	Input     map[string]any `json:"input,omitempty"`
	Thinking  string         `json:"thinking,omitempty"`
	Signature string         `json:"signature,omitempty"`
	Data      string         `json:"data,omitempty"`
}

// Finish reason for the completion of the generation.
const (
	AnthropicCompletionReasonEndTurn      = "end_turn"
	AnthropicCompletionReasonMaxTokens    = "max_tokens"
	AnthropicCompletionReasonStopSequence = "stop_sequence"
)

// AnthropicLatestVersion is the anthropic_version Bedrock requires in a Claude request body.
const (
	AnthropicLatestVersion = "bedrock-2023-05-31"
)

// Role attribute for the anthropic message.
const (
	AnthropicSystem        = "system"
	AnthropicRoleUser      = "user"
	AnthropicRoleAssistant = "assistant"
)

// Type attribute for the anthropic message.
const (
	AnthropicMessageTypeText       = "text"
	AnthropicMessageTypeImage      = "image"
	AnthropicMessageTypeToolUse    = "tool_use"
	AnthropicMessageTypeToolResult = "tool_result"
)

func createAnthropicCompletion(ctx context.Context,
	client legacyRuntime,
	modelID string,
	messages []Message,
	options llms.CallOptions,
	warn *llms.Warnings,
) (*llms.ContentResponse, error) {
	inputContents, systemPrompt, err := processInputMessagesAnthropic(withReasoning(messages, modelID, reasoning.ForClaude))
	if err != nil {
		return nil, err
	}
	last := len(inputContents) - 1
	if err := llms.CheckClaudePrefill(modelID, last >= 0 && inputContents[last].Role == AnthropicRoleAssistant); err != nil {
		return nil, err
	}

	tools := make([]anthropicTool, 0, len(options.Tools))
	for _, tool := range options.Tools {
		if tool.Function == nil {
			continue
		}
		tools = append(tools, anthropicTool{
			Name:        tool.Function.Name,
			Description: tool.Function.Description,
			InputSchema: toolcall.Schema(tool.Function.Parameters),
		})
	}

	// Prepare system prompt - omit if empty
	var system any
	if systemPrompt != "" {
		system = systemPrompt
	}

	maxTokens := maxTokensOnTheWire(warn, modelID, options, 2048)
	input := anthropicTextGenerationInput{
		AnthropicVersion: AnthropicLatestVersion,
		MaxTokens:        maxTokens,
		System:           system,
		Messages:         inputContents,
		Temperature:      claudeTemperature(modelID, options.Temperature),
		TopP:             unitRange(options.GetTopP()),
		TopK:             claudeTopK(options.GetTopK()),
		StopSequences:    options.StopWords,
		Tools:            tools,
		ToolChoice:       anthropicToolChoiceOnWire(options.ToolChoice, len(tools) > 0),
	}

	if err := applyAnthropicReasoning(&input, options.Reasoning, modelID, maxTokens, warn); err != nil {
		return nil, err
	}
	if input.Thinking != nil {
		input.MaxTokens = reasoning.ClaudeMaxTokensForBudget(input.Thinking.BudgetTokens, input.MaxTokens)
	}

	// Structured output rides in output_config.format, merged with any effort set
	// by applyAnthropicReasoning (the two are independent).
	if err := applyAnthropicStructuredOutput(&input, modelID, options.StructuredOutput, warn); err != nil {
		return nil, err
	}

	fitAnthropicCacheTTLs(warn, modelID, input.Messages)
	reportLegacyAnthropic(warn, modelID, options, &input)

	body, err := json.Marshal(input)
	if err != nil {
		return nil, err
	}

	if options.StreamingFunc != nil {
		modelInput := &bedrockruntime.InvokeModelWithResponseStreamInput{
			ModelId:     aws.String(modelID),
			Accept:      aws.String("*/*"),
			ContentType: aws.String("application/json"),
			Body:        body,
		}
		streamResp, err := parseStreamingCompletionResponse(ctx, client, modelInput, options)
		if err != nil {
			return streamResp, err
		}
		// Validate the assembled stream too — a structured-output guarantee must
		// hold on both API paths.
		if err := validateStructuredResponse(options.StructuredOutput, modelID, streamResp); err != nil {
			return streamResp, err
		}
		return streamResp, nil
	}

	modelInput := &bedrockruntime.InvokeModelInput{
		ModelId:     aws.String(modelID),
		Accept:      aws.String("*/*"),
		ContentType: aws.String("application/json"),
		Body:        body,
	}
	resp, err := client.InvokeModel(ctx, modelInput)
	if err != nil {
		return nil, err
	}

	var output anthropicTextGenerationOutput
	err = decodeExactNumbers(resp.Body, &output)
	if err != nil {
		return nil, err
	}

	if len(output.Content) == 0 {
		return nil, errors.New("no results")
	}

	Contentchoices := make([]*llms.ContentChoice, 0)

	// Group content blocks by type for this choice
	var textContent string
	var thoughts reasoning.Collector
	var toolCalls []llms.ToolCall

	for _, c := range output.Content {
		switch c.Type {
		case "text":
			textContent += c.Text
		case "thinking":
			thoughts.Thought(c.Thinking, []byte(c.Signature))
		case "redacted_thinking":
			thoughts.Encrypted([]byte(c.Data))
		case "tool_use":
			argumentsJSON, err := json.Marshal(c.Input)
			if err != nil {
				return nil, fmt.Errorf("failed to marshal tool use arguments: %w", err)
			}
			toolCalls = append(toolCalls, llms.ToolCall{
				ID:   c.ID,
				Type: "function",
				FunctionCall: &llms.FunctionCall{
					Name:      c.Name,
					Arguments: string(argumentsJSON),
				},
			})
			thoughts.ToolCall()
		}
	}

	// Create single choice with all content
	choice := &llms.ContentChoice{
		Content:        textContent,
		Reasoning:      thoughts.Reasoning(),
		ToolCalls:      toolCalls,
		StopReason:     output.StopReason,
		Truncated:      llms.IsTruncated(output.StopReason),
		GenerationInfo: map[string]any{},
	}
	applyAnthropicUsage(choice.GenerationInfo, output.Usage)
	Contentchoices = append(Contentchoices, choice)

	contentResp := &llms.ContentResponse{
		Choices: Contentchoices,
	}
	if output.StopReason == "refusal" {
		refusal := &llms.ErrModelRefusal{
			Provider:                 "bedrock",
			Message:                  textContent,
			InputTokens:              int(output.Usage.InputTokens),
			OutputTokens:             int(output.Usage.OutputTokens),
			CacheCreationInputTokens: int(output.Usage.CacheCreationInputTokens),
			CacheReadInputTokens:     int(output.Usage.CacheReadInputTokens),
		}
		if output.StopDetails != nil {
			refusal.Category = output.StopDetails.Category
			refusal.Explanation = output.StopDetails.Explanation
		}
		return contentResp, refusal
	}
	if err := validateStructuredResponse(options.StructuredOutput, modelID, contentResp); err != nil {
		return contentResp, err
	}
	return contentResp, nil
}

func anthropicToolChoiceOnWire(choice any, hasTools bool) any {
	if !hasTools {
		return nil
	}
	var wire map[string]any
	switch kind, name := llms.ClassifyToolChoice(choice); kind {
	case llms.ToolChoiceNamed:
		wire = map[string]any{"type": "tool", "name": name}
	case llms.ToolChoiceAny:
		wire = map[string]any{"type": "any"}
	case llms.ToolChoiceAuto:
		wire = map[string]any{"type": "auto"}
	case llms.ToolChoiceNone:
		return map[string]any{"type": "none"}
	default:
		return nil
	}
	if llms.DisablesParallelToolUse(choice) {
		wire["disable_parallel_tool_use"] = true
	}
	return wire
}

func mergeAnthropicUsage(into anthropicUsage, updates ...anthropicUsage) anthropicUsage {
	for _, u := range updates {
		if u.InputTokens != 0 {
			into.InputTokens = u.InputTokens
		}
		if u.OutputTokens != 0 {
			into.OutputTokens = u.OutputTokens
		}
		if u.CacheCreationInputTokens != 0 {
			into.CacheCreationInputTokens = u.CacheCreationInputTokens
		}
		if u.CacheReadInputTokens != 0 {
			into.CacheReadInputTokens = u.CacheReadInputTokens
		}
		if u.CacheCreation.Ephemeral5mInputTokens != 0 {
			into.CacheCreation.Ephemeral5mInputTokens = u.CacheCreation.Ephemeral5mInputTokens
		}
		if u.CacheCreation.Ephemeral1hInputTokens != 0 {
			into.CacheCreation.Ephemeral1hInputTokens = u.CacheCreation.Ephemeral1hInputTokens
		}
		if u.OutputTokensDetails.ThinkingTokens != 0 {
			into.OutputTokensDetails.ThinkingTokens = u.OutputTokensDetails.ThinkingTokens
		}
	}
	return into
}

func applyAnthropicUsage(info map[string]any, usage anthropicUsage) {
	if info == nil {
		return
	}

	promptTokens := int(usage.InputTokens) +
		int(usage.CacheCreationInputTokens) + int(usage.CacheReadInputTokens)

	info["input_tokens"] = int(usage.InputTokens)
	info["output_tokens"] = int(usage.OutputTokens)
	info["PromptTokens"] = promptTokens
	info["CompletionTokens"] = int(usage.OutputTokens)
	info["TotalTokens"] = promptTokens + int(usage.OutputTokens)
	info["CacheReadInputTokens"] = int(usage.CacheReadInputTokens)
	info["CacheCreationInputTokens"] = int(usage.CacheCreationInputTokens)
	info["CacheCreationEphemeral5mInputTokens"] = int(usage.CacheCreation.Ephemeral5mInputTokens)
	info["CacheCreationEphemeral1hInputTokens"] = int(usage.CacheCreation.Ephemeral1hInputTokens)
	info["PromptCachedTokens"] = int(usage.CacheReadInputTokens)
	info["ReasoningTokens"] = int(usage.OutputTokensDetails.ThinkingTokens)
}

type streamingCompletionResponseChunk struct {
	Type  string `json:"type"`
	Index int    `json:"index"`
	Delta struct {
		Type         string `json:"type"`
		Text         string `json:"text"`
		PartialJSON  string `json:"partial_json"`
		StopReason   string `json:"stop_reason"`
		StopSequence any    `json:"stop_sequence"`
		Thinking     string `json:"thinking,omitempty"`
		Signature    string `json:"signature,omitempty"`
	} `json:"delta"`
	ContentBlock struct {
		Type  string         `json:"type"`
		ID    string         `json:"id"`
		Name  string         `json:"name"`
		Input map[string]any `json:"input"`
		Data  string         `json:"data"`
	} `json:"content_block"`
	AmazonBedrockInvocationMetrics struct {
		InputTokenCount   int32 `json:"inputTokenCount"`
		OutputTokenCount  int32 `json:"outputTokenCount"`
		InvocationLatency int32 `json:"invocationLatency"`
		FirstByteLatency  int32 `json:"firstByteLatency"`
	} `json:"amazon-bedrock-invocationMetrics"`
	Usage   anthropicUsage         `json:"usage"`
	Message anthropicStreamMessage `json:"message"`
}

type anthropicStreamMessage struct {
	ID           string         `json:"id"`
	Type         string         `json:"type"`
	Role         string         `json:"role"`
	Content      []any          `json:"content"`
	Model        string         `json:"model"`
	StopReason   any            `json:"stop_reason"`
	StopSequence any            `json:"stop_sequence"`
	Usage        anthropicUsage `json:"usage"`
}

func parseStreamingCompletionResponse(ctx context.Context, client legacyRuntime, modelInput *bedrockruntime.InvokeModelWithResponseStreamInput, options llms.CallOptions) (*llms.ContentResponse, error) {
	output, err := client.InvokeModelWithResponseStream(ctx, modelInput)
	if err != nil {
		return nil, err
	}
	stream := output.GetStream()
	if stream == nil {
		return nil, errors.New("no stream")
	}
	defer stream.Close()
	defer streaming.CallWithDone(ctx, options.StreamingFunc) //nolint:errcheck

	contentchoices := []*llms.ContentChoice{{GenerationInfo: map[string]any{}}}
	var usage anthropicUsage
	var streamedContent strings.Builder
	var currentToolCall *streaming.ToolCall
	var toolCalls []llms.ToolCall
	var thoughts streamedReasoning

	var streamErr error

DoStream:
	for e := range stream.Events() {

		if v, ok := e.(*types.ResponseStreamMemberChunk); ok {
			var resp streamingCompletionResponseChunk
			if err := json.NewDecoder(bytes.NewReader(v.Value.Bytes)).Decode(&resp); err != nil {
				streamErr = err
				break DoStream
			}

			switch resp.Type {
			case "message_start":
				usage = mergeAnthropicUsage(usage, resp.Message.Usage, resp.Usage)
				applyAnthropicUsage(contentchoices[0].GenerationInfo, usage)
			case "content_block_start":
				switch resp.ContentBlock.Type {
				case "tool_use":
					thoughts.toolCall(int32(resp.Index))
					currentToolCall = &streaming.ToolCall{
						ID:   resp.ContentBlock.ID,
						Name: resp.ContentBlock.Name,
					}
				case "redacted_thinking":
					thoughts.encrypted(int32(resp.Index), []byte(resp.ContentBlock.Data))
				}
			case "content_block_delta":
				switch resp.Delta.Type {
				case "text_delta":
					streamedContent.WriteString(resp.Delta.Text)
					if err = streaming.CallWithText(ctx, options.StreamingFunc, resp.Delta.Text); err != nil {
						streamErr = err
						break DoStream
					}
				case "thinking_delta":
					thoughts.signature(int32(resp.Index), resp.Delta.Signature)
					if resp.Delta.Thinking != "" {
						thoughts.text(int32(resp.Index), resp.Delta.Thinking)
						chunk := streaming.Chunk{
							Type:      streaming.ChunkTypeReasoning,
							Reasoning: &reasoning.ContentReasoning{Content: resp.Delta.Thinking},
						}
						if err = options.StreamingFunc(ctx, chunk); err != nil {
							streamErr = err
							break DoStream
						}
					}
				case "signature_delta":
					thoughts.signature(int32(resp.Index), resp.Delta.Signature)
				case "input_json_delta":
					if currentToolCall != nil {
						// Bedrock already sends deltas in PartialJSON, not full accumulated JSON
						delta := resp.Delta.PartialJSON

						// Accumulate for final tool call response
						currentToolCall.Arguments += delta

						// Send delta to maintain compatibility with original Anthropic behavior
						if delta != "" {
							deltaToolCall := streaming.NewToolCall(currentToolCall.ID, currentToolCall.Name, delta)
							if err = streaming.CallWithToolCall(ctx, options.StreamingFunc, deltaToolCall); err != nil {
								streamErr = err
								break DoStream
							}
						}
					}
				}
			case "content_block_stop":
				if currentToolCall != nil {
					if currentToolCall.Arguments == "" {
						currentToolCall.Arguments = "{}"
					}
					// Add completed tool call to final response
					toolCalls = append(toolCalls, llms.ToolCall{
						ID:   currentToolCall.ID,
						Type: "function",
						FunctionCall: &llms.FunctionCall{
							Name:      currentToolCall.Name,
							Arguments: currentToolCall.Arguments,
						},
					})
					currentToolCall = nil
				}
			case "message_delta":
				contentchoices[0].StopReason = resp.Delta.StopReason
				contentchoices[0].Truncated = llms.IsTruncated(resp.Delta.StopReason)
				usage = mergeAnthropicUsage(usage, resp.Message.Usage, resp.Usage)
				applyAnthropicUsage(contentchoices[0].GenerationInfo, usage)
			}
		}
	}
	if streamErr == nil {
		streamErr = streamEndError(ctx, contentchoices[0].StopReason != "", stream.Err())
	}

	// Add tool calls to the final response
	contentchoices[0].ToolCalls = toolCalls
	contentchoices[0].Reasoning = thoughts.result()

	contentchoices[0].Content = streamedContent.String()

	response := &llms.ContentResponse{Choices: contentchoices}
	if streamErr != nil {
		return response, streamErr
	}
	if contentchoices[0].StopReason == "refusal" {
		return response, &llms.ErrModelRefusal{
			Provider:                 "bedrock",
			Message:                  streamedContent.String(),
			InputTokens:              int(usage.InputTokens),
			OutputTokens:             int(usage.OutputTokens),
			CacheCreationInputTokens: int(usage.CacheCreationInputTokens),
			CacheReadInputTokens:     int(usage.CacheReadInputTokens),
		}
	}
	return response, nil
}

// process the input messages to anthropic supported input
// returns the input content and system prompt.
func processInputMessagesAnthropic(messages []Message) ([]*anthropicTextGenerationInputMessage, string, error) {
	chunkedMessages := make([][]Message, 0, len(messages))
	currentChunk := make([]Message, 0, len(messages))
	var lastRole llms.ChatMessageType
	for _, message := range messages {
		if message.Role != lastRole {
			if len(currentChunk) > 0 {
				chunkedMessages = append(chunkedMessages, currentChunk)
			}
			currentChunk = make([]Message, 0, len(messages))
		}
		currentChunk = append(currentChunk, message)
		lastRole = message.Role
	}
	if len(currentChunk) > 0 {
		chunkedMessages = append(chunkedMessages, currentChunk)
	}

	inputContents := make([]*anthropicTextGenerationInputMessage, 0, len(messages))
	var systemPrompt string
	isLeftOut := false
	for _, chunk := range chunkedMessages {
		role, err := getAnthropicRole(chunk[0].Role)
		if err != nil {
			return nil, "", err
		}
		if role == AnthropicSystem {
			if systemPrompt != "" {
				return nil, "", errors.New("multiple system prompts")
			}
			for _, message := range chunk {
				if message.Type != AnthropicMessageTypeText {
					return nil, "", errors.New("system prompt must be text")
				}
				c, err := getAnthropicInputContent(message)
				if err != nil {
					return nil, "", err
				}
				systemPrompt += c.Text
			}
			continue
		}
		var thoughts []reasoning.Block
		toolUses := 0
		for _, message := range chunk {
			if message.Role == llms.ChatMessageTypeAI {
				thoughts = append(thoughts, message.Reasoning.Sequence()...)
			}
			if message.Type == AnthropicMessageTypeToolUse {
				toolUses++
			}
		}
		placed := reasoning.GroupByToolCalls(thoughts, toolUses)

		content := make([]anthropicTextGenerationInputContent, 0, len(chunk)+len(thoughts))
		content = appendAnthropicThinking(content, placed[0])
		emitted := 0
		for _, message := range chunk {
			isBlank := message.Content == "" || role == AnthropicRoleAssistant && strings.TrimSpace(message.Content) == ""
			if message.Type == AnthropicMessageTypeText && isBlank {
				moveCacheMarkBack(content, message.CacheControl)
				continue
			}
			block, err := getAnthropicInputContent(message)
			if err != nil {
				return nil, "", err
			}
			content = append(content, block)
			if message.Type == AnthropicMessageTypeToolUse {
				emitted++
				content = appendAnthropicThinking(content, placed[emitted])
			}
		}
		if len(content) == 0 {
			isLeftOut = true
			continue
		}
		if last := len(inputContents) - 1; isLeftOut && last >= 0 && inputContents[last].Role == role {
			inputContents[last].Content = append(inputContents[last].Content, content...)
		} else {
			inputContents = append(inputContents, &anthropicTextGenerationInputMessage{Role: role, Content: content})
		}
		isLeftOut = false
	}
	return inputContents, systemPrompt, nil
}

func appendAnthropicThinking(
	content []anthropicTextGenerationInputContent, blocks []reasoning.Block,
) []anthropicTextGenerationInputContent {
	for _, block := range blocks {
		if block.Redacted != nil {
			content = append(content, anthropicTextGenerationInputContent{Type: "redacted_thinking", Data: string(block.Redacted)})
			continue
		}
		content = append(content, anthropicTextGenerationInputContent{
			Type:      "thinking",
			Thinking:  block.Text,
			Signature: string(block.Signature),
		})
	}
	return content
}

// process the role of the message to anthropic supported role.
func getAnthropicRole(role llms.ChatMessageType) (string, error) {
	switch role {
	case llms.ChatMessageTypeSystem:
		return AnthropicSystem, nil

	case llms.ChatMessageTypeAI:
		return AnthropicRoleAssistant, nil

	case llms.ChatMessageTypeGeneric:
		fallthrough
	case llms.ChatMessageTypeHuman:
		return AnthropicRoleUser, nil
	case llms.ChatMessageTypeTool:
		return AnthropicRoleUser, nil
	case llms.ChatMessageTypeFunction:
		fallthrough
	default:
		return "", errors.New("role not supported")
	}
}

func moveCacheMarkBack(content []anthropicTextGenerationInputContent, mark *CacheControl) {
	if mark == nil {
		return
	}
	for i := len(content) - 1; i >= 0; i-- {
		switch content[i].Type {
		case "thinking", "redacted_thinking":
			continue
		}
		if content[i].CacheControl == nil {
			content[i].CacheControl = &anthropicCacheControl{Type: mark.Type, TTL: mark.TTL}
		}
		return
	}
}

func getAnthropicInputContent(message Message) (anthropicTextGenerationInputContent, error) {
	var c anthropicTextGenerationInputContent
	switch message.Type {
	case AnthropicMessageTypeText:
		c = anthropicTextGenerationInputContent{
			Type: message.Type,
			Text: message.Content,
		}
		if message.CacheControl != nil {
			c.CacheControl = &anthropicCacheControl{
				Type: message.CacheControl.Type,
				TTL:  message.CacheControl.TTL,
			}
		}
	case AnthropicMessageTypeImage:
		if mimeTypeToFormat(message.MimeType) == "" {
			return anthropicTextGenerationInputContent{},
				fmt.Errorf("%w: %s", ErrUnsupportedImageFormat, message.MimeType)
		}
		c = anthropicTextGenerationInputContent{
			Type: message.Type,
			Source: &anthropicBinGenerationInputSource{
				Type:      "base64",
				MediaType: message.MimeType,
				Data:      base64.StdEncoding.EncodeToString([]byte(message.Content)),
			},
		}
	case AnthropicMessageTypeToolUse:
		if message.ToolCall != nil {
			c = anthropicTextGenerationInputContent{
				Type:  message.Type,
				ID:    toolcall.SpelledID(message.ToolCall.ID),
				Name:  message.ToolCall.Name,
				Input: message.ToolCall.Arguments,
			}
		}
	case AnthropicMessageTypeToolResult:
		if message.ToolResult != nil {
			c = anthropicTextGenerationInputContent{
				Type:      message.Type,
				ToolUseID: toolcall.SpelledID(message.ToolResult.ToolCallID),
				Content:   message.ToolResult.Content,
			}
			if message.CacheControl != nil {
				c.CacheControl = &anthropicCacheControl{
					Type: message.CacheControl.Type,
					TTL:  message.CacheControl.TTL,
				}
			}
		}
	}

	return c, nil
}

func claudeTemperature(modelID string, asked *float64) *float64 {
	if asked == nil {
		return nil
	}
	temperature := reasoning.ClaudeClampTemperature(modelID, *asked)
	return &temperature
}

// applyAnthropicReasoning resolves the thinking mechanism from the model via the
// reasoning capability resolver: an adaptive-only generation gets adaptive
// thinking and drops sampling params, a budget-only generation gets budget
// thinking, and the caller's preference is honored where the model supports both.
func applyAnthropicReasoning(
	input *anthropicTextGenerationInput, cfg *llms.ReasoningConfig, modelID string, maxTokens int, warn *llms.Warnings,
) error {
	// Adaptive-only models reject sampling params even without thinking.
	if reasoning.ClaudeRejectsSampling(modelID) {
		input.Temperature = nil
		input.TopP = 0
		input.TopK = 0
	}
	if reasoning.ClaudeMutuallyExclusiveSampling(modelID) && input.Temperature != nil && input.TopP != 0 {
		input.TopP = 0
	}

	switch cfg.ResolveMode() {
	case llms.ReasoningDefault:
		return nil
	case llms.ReasoningOff:
		switch reasoning.ResolveOff(modelID, reasoning.ProviderBedrock) {
		case reasoning.OffDisableClaude:
			input.Thinking = &anthropicThinkingPayload{Type: "disabled"}
		case reasoning.OffBetweenToolsClaude:
			input.Thinking = &anthropicThinkingPayload{Type: "between_tools"}
		case reasoning.OffUnsupported:
			switch reasoning.InheritedOffWire(modelID, reasoning.ProviderBedrock) { //nolint:exhaustive // only Claude-relevant wires are handled; others are a no-op
			case reasoning.OffDisableClaude:
				input.Thinking = &anthropicThinkingPayload{Type: "disabled"}
			case reasoning.OffBetweenToolsClaude:
				input.Thinking = &anthropicThinkingPayload{Type: "between_tools"}
			}
		}
		return nil
	}

	setAdaptive := func() {
		input.Thinking = &anthropicThinkingPayload{Type: "adaptive", Display: "summarized"}
		if !cfg.DelegatesDepth() {
			input.OutputConfig = &anthropicOutputConfig{Effort: reasoning.ClaudeClampEffort(modelID, string(cfg.GetEffort(maxTokens)), reasoning.ProviderBedrock)}
		}
		input.Temperature = nil
		input.TopP = 0
		input.TopK = 0
	}
	setBudget := func() error {
		tokens := reasoning.ClaudeClampBudget(modelID, cfg.GetTokens(maxTokens))
		if tokens <= 0 {
			return &reasoning.ErrEffortHasNoBudget{Model: modelID, Effort: string(cfg.GetEffort(maxTokens))}
		}
		input.Thinking = &anthropicThinkingPayload{Type: "enabled", BudgetTokens: tokens}
		if reasoning.ClaudeSupportsEffortWithBudget(modelID, reasoning.ProviderBedrock) {
			input.OutputConfig = &anthropicOutputConfig{Effort: reasoning.ClaudeClampEffort(modelID, string(cfg.GetEffort(maxTokens)), reasoning.ProviderBedrock)}
		}
		if reasoning.ClaudeRejectsSampling(modelID) {
			input.Temperature = nil
		} else {
			thinkingTemperature := 1.0
			input.Temperature = &thinkingTemperature
		}
		input.TopP = 0
		input.TopK = 0
		return nil
	}

	switch reasoning.ResolveMechanism(modelID, cfg.Adaptive, true, supportsAnthropicReasoning(modelID)) {
	case reasoning.MechanismAdaptive:
		setAdaptive()
	case reasoning.MechanismBudget:
		err := setBudget()
		var noBudget *reasoning.ErrEffortHasNoBudget
		if !errors.As(err, &noBudget) || warn.KeepRefusal(modelID, "WithReasoning", noBudget.Effort,
			reasoning.ClaudeClampEffort(modelID, noBudget.Effort, reasoning.ProviderBedrock), err) {
			return err
		}
		setAdaptive()
	}
	return nil
}

func supportsAnthropicReasoning(modelID string) bool {
	return reasoning.IsReasoningModel(modelID)
}
