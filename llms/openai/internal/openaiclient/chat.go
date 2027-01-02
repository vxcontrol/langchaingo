package openaiclient

import (
	"bufio"
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"reflect"
	"slices"
	"strings"
	"unicode"

	"github.com/vxcontrol/langchaingo/internal/streamend"
	"github.com/vxcontrol/langchaingo/internal/toolcall"
	"github.com/vxcontrol/langchaingo/internal/vendorerr"
	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

const (
	// DefaultChatModel is the model the client substitutes when none is set. It is
	// exported so capability decisions in the adapter key off the same model the
	// request will actually run on.
	DefaultChatModel = "gpt-5.4-mini"
)

var ErrContentExclusive = errors.New("only one of Content / MultiContent allowed in message")

type StreamOptions struct {
	// If set, an additional chunk will be streamed before the data: [DONE] message.
	// The usage field on this chunk shows the token usage statistics for the entire request,
	// and the choices field will always be an empty array.
	// All other chunks will also include a usage field, but with a null value.
	IncludeUsage bool `json:"include_usage,omitempty"`
}

// ReasoningOptions is enabling reasoning if the model supports it.
// There should have to use one of the fields: effort or max_tokens.
type ReasoningOptions struct {
	Effort    llms.ReasoningEffort `json:"effort,omitempty"`
	MaxTokens int                  `json:"max_tokens,omitempty"`
}

type ThinkingOptions struct {
	Type         string `json:"type"`
	BudgetTokens int    `json:"budget_tokens,omitempty"`
	Display      string `json:"display,omitempty"`
}

// ChatRequest is a request to complete a chat completion..
type ChatRequest struct {
	Model               string           `json:"model"`
	Messages            []*ChatMessage   `json:"messages"`
	Temperature         *float64         `json:"temperature,omitempty"`
	TopK                *int             `json:"top_k,omitempty"`
	TopP                *float64         `json:"top_p,omitempty"`
	MinP                *float64         `json:"min_p,omitempty"`
	EnableThinking      *bool            `json:"enable_thinking,omitempty"`
	ChatTemplateKwargs  map[string]any   `json:"chat_template_kwargs,omitempty"`
	ThinkingBudget      *int             `json:"thinking_budget,omitempty"`
	Thinking            *ThinkingOptions `json:"thinking,omitempty"`
	MaxTokens           *int             `json:"max_tokens,omitempty"`
	MaxCompletionTokens *int             `json:"max_completion_tokens,omitempty"`
	N                   *int             `json:"n,omitempty"`
	StopWords           []string         `json:"stop,omitempty"`
	Stream              bool             `json:"stream,omitempty"`
	FrequencyPenalty    *float64         `json:"frequency_penalty,omitempty"`
	PresencePenalty     *float64         `json:"presence_penalty,omitempty"`
	RepetitionPenalty   *float64         `json:"repetition_penalty,omitempty"`
	Verbosity           *string          `json:"verbosity,omitempty"`
	Seed                *int             `json:"seed,omitempty"`
	RandomSeed          *int             `json:"random_seed,omitempty"`
	PromptCacheKey      string           `json:"prompt_cache_key,omitempty"`

	PromptCacheOptions *PromptCacheOptions `json:"prompt_cache_options,omitempty"`

	// ReasoningEffort enables reasoning mode for models that support it.
	// Set this field when you want to use the legacy reasoning configuration.
	// Do not use ReasoningEffort together with Reasoning; only one should be set at a time.
	ReasoningEffort *llms.ReasoningEffort `json:"reasoning_effort,omitempty"`

	// Reasoning provides advanced reasoning configuration for models that support it.
	// Use either the Effort or MaxTokens field to control reasoning behavior.
	// This field should be set when using the modern reasoning format.
	// Do not set both Reasoning and ReasoningEffort at the same time, as they are mutually exclusive.
	Reasoning *ReasoningOptions `json:"reasoning,omitempty"`

	// ResponseFormat is the format of the response. Its wire value is either the
	// typed public builder or a verbatim WithStructuredOutput schema; both are held
	// by the internal responseFormatField so the raw-schema path never rides on the
	// public ResponseFormat type. Set it via SetResponseFormat / SetStructuredOutputSchema.
	ResponseFormat *responseFormatField `json:"response_format,omitempty"`

	// LogProbs indicates whether to return log probabilities of the output tokens or not.
	// If true, returns the log probabilities of each output token returned in the content of message.
	// This option is currently not available on the gpt-4-vision-preview model.
	LogProbs bool `json:"logprobs,omitempty"`
	// TopLogProbs is an integer between 0 and 5 specifying the number of most likely tokens to return at each
	// token position, each with an associated log probability.
	// logprobs must be set to true if this parameter is used.
	TopLogProbs int `json:"top_logprobs,omitempty"`

	Tools []Tool `json:"tools,omitempty"`
	// This can be either a string or a ToolChoice object.
	// If it is a string, it should be one of 'none', or 'auto', otherwise it should be a ToolChoice object specifying a specific tool to use.
	ToolChoice any `json:"tool_choice,omitempty"`

	// Options for streaming response. Only set this when you set stream: true.
	StreamOptions *StreamOptions `json:"stream_options,omitempty"`

	// StreamingFunc is a function to be called for each chunk of a streaming response.
	// Return an error to stop streaming early.
	StreamingFunc streaming.Callback `json:"-"`

	// Deprecated: use Tools instead.
	Functions []FunctionDefinition `json:"functions,omitempty"`
	// Deprecated: use ToolChoice instead.
	FunctionCallBehavior FunctionCallBehavior `json:"function_call,omitempty"`

	// Metadata allows you to specify additional information that will be passed to the model.
	Metadata map[string]any `json:"metadata,omitempty"`

	// WebSearchOptions configures web search behavior for search-enabled models
	// like gpt-4o-search-preview and gpt-4o-mini-search-preview.
	WebSearchOptions *WebSearchOptions `json:"web_search_options,omitempty"`

	// ExtraBody allows passing additional fields that will be merged into the request body.
	ExtraBody map[string]any `json:"-"`
}

// SetResponseFormat sets the response_format from the typed public builder (or the
// json_object shortcut). Passing nil clears it.
func (r *ChatRequest) SetResponseFormat(rf *ResponseFormat) {
	if rf == nil {
		r.ResponseFormat = nil
		return
	}
	r.ResponseFormat = &responseFormatField{typed: rf}
}

// ToolType is the type of a tool.
type ToolType string

const (
	ToolTypeFunction ToolType = "function"
)

// WebSearchOptions configures web search behavior for OpenAI models.
// This is used with search-enabled models like gpt-4o-search-preview.
type WebSearchOptions struct {
	// SearchContextSize controls how much context is gathered from web search.
	// Valid values: "low", "medium", "high". Higher values provide more context
	// but increase latency and cost.
	SearchContextSize string `json:"search_context_size,omitempty"`

	// UserLocation provides approximate user location for localized search results.
	UserLocation *UserLocation `json:"user_location,omitempty"`
}

// UserLocation represents the user's approximate location for web search.
type UserLocation struct {
	// Type must be "approximate" for user-provided location.
	Type string `json:"type"`

	// Approximate contains the approximate location details.
	Approximate *ApproximateLocation `json:"approximate,omitempty"`
}

// ApproximateLocation contains approximate location information.
type ApproximateLocation struct {
	// Country is the two-letter ISO country code (e.g., "US", "GB").
	Country string `json:"country,omitempty"`

	// City is the city name (e.g., "San Francisco", "London").
	City string `json:"city,omitempty"`

	// Region is the region or state (e.g., "California", "London").
	Region string `json:"region,omitempty"`
}

// Tool is a tool to use in a chat request.
type Tool struct {
	Type     ToolType           `json:"type"`
	Function FunctionDefinition `json:"function,omitempty"`
}

// ToolChoice is a choice of a tool to use.
type ToolChoice struct {
	Type     ToolType     `json:"type"`
	Function ToolFunction `json:"function,omitempty"`
}

// ToolFunction is a function to be called in a tool choice.
type ToolFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

func (f *ToolFunction) UnmarshalJSON(data []byte) error {
	var function struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	}
	_ = json.Unmarshal(data, &function)
	f.Name = function.Name
	// Mistral documents the arguments as an object or a string.
	if err := json.Unmarshal(function.Arguments, &f.Arguments); err != nil {
		f.Arguments = string(function.Arguments)
	}
	return nil
}

// ToolCall is a call to a tool.
type ToolCall struct {
	ID       string       `json:"id,omitempty"`
	Type     ToolType     `json:"type"`
	Function ToolFunction `json:"function,omitempty"`
}

type ResponseFormatJSONSchemaProperty struct {
	Type                 string                                       `json:"type"`
	Description          string                                       `json:"description,omitempty"`
	Enum                 []interface{}                                `json:"enum,omitempty"`
	Items                *ResponseFormatJSONSchemaProperty            `json:"items,omitempty"`
	Properties           map[string]*ResponseFormatJSONSchemaProperty `json:"properties,omitempty"`
	AdditionalProperties bool                                         `json:"additionalProperties"`
	Required             []string                                     `json:"required,omitempty"`
	Ref                  string                                       `json:"$ref,omitempty"`
}

// ResponseFormatJSONSchema is the provider-specific typed JSON Schema builder. Its
// shape is unchanged (exported via the openai package alias) so it stays source
// compatible: same fields, still comparable.
type ResponseFormatJSONSchema struct {
	Name   string                            `json:"name"`
	Strict bool                              `json:"strict"`
	Schema *ResponseFormatJSONSchemaProperty `json:"schema"`
}

// ResponseFormat is the format of the response. It carries only the exported
// public shape (Type, JSONSchema) so the type stays comparable and, as a public
// alias, keeps its layout and default marshaling — the verbatim-schema path for
// the general WithStructuredOutput flow lives on ChatRequest instead (see
// ChatRequest.rawResponseFormat), never on this public type.
type ResponseFormat struct {
	Type       string                    `json:"type"`
	JSONSchema *ResponseFormatJSONSchema `json:"json_schema,omitempty"`
}

// rawResponseFormatJSONSchema carries a verbatim JSON Schema for the general
// WithStructuredOutput path. It is internal to ChatRequest serialization and is
// never exposed through the public openai aliases, so an arbitrary JSON Schema
// construct reaches the wire without touching the public types.
type rawResponseFormatJSONSchema struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Strict      bool            `json:"strict"`
	Schema      json.RawMessage `json:"schema"`
}

// rawResponseFormatEnvelope is the response_format object emitted for a raw schema.
type rawResponseFormatEnvelope struct {
	Type       string                       `json:"type"`
	JSONSchema *rawResponseFormatJSONSchema `json:"json_schema,omitempty"`
}

// responseFormatField is ChatRequest's internal response_format value. It carries
// either the typed public builder or a verbatim raw schema and serializes to the
// same wire shape either would, so raw-schema support stays off the public
// ResponseFormat type without changing the request wire format or field order.
type responseFormatField struct {
	typed *ResponseFormat
	raw   *rawResponseFormatJSONSchema
}

func (f responseFormatField) MarshalJSON() ([]byte, error) {
	if f.raw != nil {
		return json.Marshal(rawResponseFormatEnvelope{Type: "json_schema", JSONSchema: f.raw})
	}
	return json.Marshal(f.typed)
}

// FormatType reports the response_format "type" this field serializes to
// ("json_schema" for a raw schema, otherwise the typed builder's Type).
func (f *responseFormatField) FormatType() string {
	if f.raw != nil {
		return "json_schema"
	}
	if f.typed != nil {
		return f.typed.Type
	}
	return ""
}

// SetStructuredOutputSchema records a verbatim JSON Schema to emit as a strict
// json_schema response_format for the general llms.WithStructuredOutput path,
// keeping the raw schema off the public ResponseFormat type.
func (r *ChatRequest) SetStructuredOutputSchema(name, description string, schema json.RawMessage) {
	r.ResponseFormat = &responseFormatField{
		raw: &rawResponseFormatJSONSchema{
			Name:        name,
			Description: description,
			Strict:      true,
			Schema:      schema,
		},
	}
}

// ChatMessage is a message in a chat request.
type ChatMessage struct { //nolint:musttag
	// The role of the author of this message. One of system, user, assistant, function, or tool.
	Role string

	// The content of the message.
	// This field is mutually exclusive with MultiContent.
	Content string

	// MultiContent is a list of content parts to use in the message.
	MultiContent []llms.ContentPart

	// The name of the author of this message. May contain a-z, A-Z, 0-9, and underscores,
	// with a maximum length of 64 characters.
	Name string

	// ToolCalls is a list of tools that were called in the message.
	ToolCalls []ToolCall `json:"tool_calls,omitempty"`

	// FunctionCall represents a function call that was made in the message.
	// Deprecated: use ToolCalls instead.
	FunctionCall *FunctionCall

	// ToolCallID is the ID of the tool call this message is for.
	// Only present in tool messages.
	ToolCallID string `json:"tool_call_id,omitempty"`

	// This field is primarily used by reasoning-capable models. It contains
	// the assistant's step-by-step reasoning or thought process, provided before the final answer.
	ReasoningContent string `json:"reasoning_content,omitempty"`

	// This field serves as a fallback for ReasoningContent. If ReasoningContent is empty,
	// Reasoning may contain the assistant's reasoning or explanation.
	Reasoning string `json:"reasoning,omitempty"`

	// Refusal is set on a response message when the model declines to answer
	// (Structured Outputs). It must not be validated as final JSON.
	Refusal string `json:"refusal,omitempty"`

	// Thinking goes out as a thinking chunk at the head of a content list
	// instead of reasoning_content. Requests only.
	Thinking string

	// KeepsEmptyReasoning sends reasoning_content even when it is empty, for a
	// vendor that refuses an assistant turn without the field. Requests only.
	KeepsEmptyReasoning bool

	ThinkingBlocks []ThinkingBlock `json:"thinking_blocks,omitempty"`

	// ReasoningItems is LiteLLM's field for the reasoning items of a call it handed
	// to the Responses API.
	ReasoningItems []ResponsesReasoningItem `json:"reasoning_items,omitempty"`
}

type ThinkingBlock struct {
	Type      string `json:"type"`
	Thinking  string `json:"thinking,omitempty"`
	Signature string `json:"signature,omitempty"`
	Data      string `json:"data,omitempty"`
}

func (b ThinkingBlock) MarshalJSON() ([]byte, error) {
	if b.Type == "redacted_thinking" {
		return json.Marshal(struct {
			Type string `json:"type"`
			Data string `json:"data"`
		}{b.Type, b.Data})
	}
	return json.Marshal(struct {
		Type      string `json:"type"`
		Thinking  string `json:"thinking"`
		Signature string `json:"signature,omitempty"`
	}{b.Type, b.Thinking, b.Signature})
}

type contentChunk struct {
	Type     string         `json:"type"`
	Text     string         `json:"text,omitempty"`
	Thinking []contentChunk `json:"thinking,omitempty"`
}

func decodeContent(raw json.RawMessage) (text, thinking string, err error) {
	if len(raw) == 0 {
		return "", "", nil
	}
	if raw[0] != '[' {
		err = json.Unmarshal(raw, &text)
		return text, "", err
	}
	var chunks []contentChunk
	err = json.Unmarshal(raw, &chunks)
	var answer, thought strings.Builder
	for _, chunk := range chunks {
		switch chunk.Type {
		case "text":
			answer.WriteString(chunk.Text)
		case "thinking":
			for _, inner := range chunk.Thinking {
				thought.WriteString(inner.Text)
			}
		}
	}
	if answer.Len()+thought.Len() > 0 {
		err = nil
	}
	return answer.String(), thought.String(), err
}

func (m ChatMessage) contentAfterThinking() []any {
	content := []any{contentChunk{Type: "thinking", Thinking: []contentChunk{{Type: "text", Text: m.Thinking}}}}
	for _, part := range m.MultiContent {
		var chunk any = part
		if text, isText := part.(llms.TextContent); isText {
			chunk = contentChunk{Type: "text", Text: text.Text}
		}
		content = append(content, chunk)
	}
	return content
}

func (m ChatMessage) MarshalJSON() ([]byte, error) {
	if m.Content != "" && m.MultiContent != nil {
		return nil, ErrContentExclusive
	}
	if m.Thinking != "" {
		return json.Marshal(struct {
			Role         string        `json:"role"`
			Content      []any         `json:"content"`
			Name         string        `json:"name,omitempty"`
			ToolCalls    []ToolCall    `json:"tool_calls,omitempty"`
			FunctionCall *FunctionCall `json:"function_call,omitempty"`
			ToolCallID   string        `json:"tool_call_id,omitempty"`
		}{m.Role, m.contentAfterThinking(), m.Name, m.ToolCalls, m.FunctionCall, m.ToolCallID})
	}
	if text, ok := isSingleTextContent(m.MultiContent); ok {
		m.Content = text
		m.MultiContent = nil
	}
	if len(m.MultiContent) > 0 {
		m.MultiContent = chatContent(m.MultiContent)
		msg := struct {
			Role         string             `json:"role"`
			Content      string             `json:"-"`
			MultiContent []llms.ContentPart `json:"content,omitempty"`
			Name         string             `json:"name,omitempty"`
			ToolCalls    []ToolCall         `json:"tool_calls,omitempty"`

			// Deprecated: use ToolCalls instead.
			FunctionCall *FunctionCall `json:"function_call,omitempty"`

			// ToolCallID is the ID of the tool call this message is for.
			// Only present in tool messages.
			ToolCallID string `json:"tool_call_id,omitempty"`

			// Reasoning content result fields
			ReasoningContent string `json:"reasoning_content,omitempty"`
			Reasoning        string `json:"reasoning,omitempty"`

			// Refusal is response-only; never sent on a request.
			Refusal string `json:"-"`

			Thinking string `json:"-"`

			KeepsEmptyReasoning bool `json:"-"`

			ThinkingBlocks []ThinkingBlock          `json:"thinking_blocks,omitempty"`
			ReasoningItems []ResponsesReasoningItem `json:"reasoning_items,omitempty"`
		}(m)
		if msg.ReasoningContent == "" && msg.Reasoning != "" {
			msg.ReasoningContent = msg.Reasoning
		}
		return marshalRequestMessage(msg, msg.KeepsEmptyReasoning && msg.ReasoningContent == "")
	}
	msg := struct {
		Role         string             `json:"role"`
		Content      string             `json:"content"`
		MultiContent []llms.ContentPart `json:"-"`
		Name         string             `json:"name,omitempty"`
		ToolCalls    []ToolCall         `json:"tool_calls,omitempty"`
		// Deprecated: use ToolCalls instead.
		FunctionCall *FunctionCall `json:"function_call,omitempty"`

		// ToolCallID is the ID of the tool call this message is for.
		// Only present in tool messages.
		ToolCallID string `json:"tool_call_id,omitempty"`

		// Reasoning content result fields
		ReasoningContent string `json:"reasoning_content,omitempty"`
		Reasoning        string `json:"reasoning,omitempty"`

		// Refusal is response-only; never sent on a request.
		Refusal string `json:"-"`

		Thinking string `json:"-"`

		KeepsEmptyReasoning bool `json:"-"`

		ThinkingBlocks []ThinkingBlock          `json:"thinking_blocks,omitempty"`
		ReasoningItems []ResponsesReasoningItem `json:"reasoning_items,omitempty"`
	}(m)
	if msg.ReasoningContent == "" && msg.Reasoning != "" {
		msg.ReasoningContent = msg.Reasoning
	}
	return marshalRequestMessage(msg, msg.KeepsEmptyReasoning && msg.ReasoningContent == "")
}

// marshalRequestMessage marshals an outgoing message and, when emptyReasoning is
// set, ends it with the empty reasoning_content that omitempty drops. The object
// always holds role, so the added field follows a comma.
func marshalRequestMessage(msg any, emptyReasoning bool) ([]byte, error) {
	out, err := json.Marshal(msg)
	if err != nil || !emptyReasoning {
		return out, err
	}
	return append(out[:len(out)-1], `,"reasoning_content":""}`...), nil
}

func chatContent(parts []llms.ContentPart) []llms.ContentPart {
	content := make([]llms.ContentPart, len(parts))
	for i, part := range parts {
		if text, isText := part.(llms.TextContent); isText {
			part = llms.TextContent{Text: text.Text}
		}
		content[i] = part
	}
	return content
}

func isSingleTextContent(parts []llms.ContentPart) (string, bool) {
	if len(parts) != 1 {
		return "", false
	}
	tc, isText := parts[0].(llms.TextContent)
	return tc.Text, isText
}

func (m *ChatMessage) UnmarshalJSON(data []byte) error {
	type fields struct {
		Role         string             `json:"role"`
		Content      string             `json:"-"`
		MultiContent []llms.ContentPart `json:"-"` // not expected in response
		Name         string             `json:"name,omitempty"`
		ToolCalls    []ToolCall         `json:"tool_calls,omitempty"`
		// Deprecated: use ToolCalls instead.
		FunctionCall *FunctionCall `json:"function_call,omitempty"`

		// ToolCallID is the ID of the tool call this message is for.
		// Only present in tool messages.
		ToolCallID string `json:"tool_call_id,omitempty"`

		// Reasoning content result fields
		ReasoningContent string `json:"reasoning_content,omitempty"`
		Reasoning        string `json:"reasoning,omitempty"`

		// Refusal is populated when the model declines under Structured Outputs.
		Refusal string `json:"refusal,omitempty"`

		Thinking string `json:"-"`

		KeepsEmptyReasoning bool `json:"-"`

		ThinkingBlocks []ThinkingBlock          `json:"thinking_blocks,omitempty"`
		ReasoningItems []ResponsesReasoningItem `json:"reasoning_items,omitempty"`
	}
	var msg struct {
		fields
		Content        json.RawMessage `json:"content"`
		ToolCalls      json.RawMessage `json:"tool_calls"`
		FunctionCall   json.RawMessage `json:"function_call"`
		ThinkingBlocks json.RawMessage `json:"thinking_blocks"`
		ReasoningItems json.RawMessage `json:"reasoning_items"`
	}
	if err := exceptMistyped(json.Unmarshal(data, &msg)); err != nil {
		return unreadable("message", err)
	}
	text, thinking, err := decodeContent(msg.Content)
	if err != nil {
		return unreadable("content", err)
	}
	*m = ChatMessage(msg.fields)
	m.Content = text
	err = json.Unmarshal(msg.ToolCalls, &m.ToolCalls)
	isUnnamed := slices.ContainsFunc(m.ToolCalls, func(call ToolCall) bool { return call.Function.Name == "" })
	if len(msg.ToolCalls) > 0 && err != nil && (exceptMistyped(err) != nil || isUnnamed) {
		return unreadable("tool_calls", err)
	}
	if err := json.Unmarshal(msg.FunctionCall, &m.FunctionCall); len(msg.FunctionCall) > 0 && err != nil {
		return unreadable("function_call", err)
	}
	_ = json.Unmarshal(msg.ThinkingBlocks, &m.ThinkingBlocks)
	_ = json.Unmarshal(msg.ReasoningItems, &m.ReasoningItems)
	if m.ReasoningContent == "" {
		m.ReasoningContent = m.Reasoning
	}
	if m.ReasoningContent == "" {
		m.ReasoningContent = thinking
	}
	return nil
}

type TopLogProbs struct {
	Token   string  `json:"token"`
	LogProb float64 `json:"logprob"`
	Bytes   []byte  `json:"bytes,omitempty"`
}

// LogProb represents the probability information for a token.
type LogProb struct {
	Token   string  `json:"token"`
	LogProb float64 `json:"logprob"`
	Bytes   []byte  `json:"bytes,omitempty"` // Omitting the field if it is null
	// TopLogProbs is a list of the most likely tokens and their log probability, at this token position.
	// In rare cases, there may be fewer than the number of requested top_logprobs returned.
	TopLogProbs []TopLogProbs `json:"top_logprobs"`
}

// LogProbs is the top-level structure containing the log probability information.
type LogProbs struct {
	// Content is a list of message content tokens with log probability information.
	Content []LogProb `json:"content"`
}

type FinishReason string

const (
	FinishReasonStop          FinishReason = "stop"
	FinishReasonLength        FinishReason = "length"
	FinishReasonFunctionCall  FinishReason = "function_call"
	FinishReasonToolCalls     FinishReason = "tool_calls"
	FinishReasonContentFilter FinishReason = "content_filter"
	FinishReasonNull          FinishReason = "null"
	FinishReasonError         FinishReason = "error"

	FinishReasonAborted                    FinishReason = "aborted"
	FinishReasonAbort                      FinishReason = "abort" // vLLM and SGLang
	FinishReasonInsufficientSystemResource FinishReason = "insufficient_system_resource"
	FinishReasonNetworkError               FinishReason = "network_error"
)

var interruptedFinishReasons = []FinishReason{
	FinishReasonError, FinishReasonAborted, FinishReasonAbort, FinishReasonInsufficientSystemResource, FinishReasonNetworkError,
}

func (r FinishReason) MarshalJSON() ([]byte, error) {
	if r == FinishReasonNull || r == "" {
		return []byte("null"), nil
	}
	return []byte(`"` + string(r) + `"`), nil // best effort to not break future API changes
}

// ChatCompletionChoice is a choice in a chat response.
type ChatCompletionChoice struct {
	Index        int            `json:"index"`
	Message      ChatMessage    `json:"message"`
	FinishReason FinishReason   `json:"finish_reason"`
	LogProbs     *LogProbs      `json:"logprobs,omitempty"`
	Error        *providerError `json:"error,omitempty"`

	Delta     json.RawMessage             `json:"delta,omitempty"`
	Reasoning *reasoning.ContentReasoning `json:"-"`
	Parts     []llms.ContentPart          `json:"-"`
}

// ChatUsage is the usage of a chat completion request.
type ChatUsage struct {
	PromptTokens             int `json:"prompt_tokens"`
	CompletionTokens         int `json:"completion_tokens"`
	TotalTokens              int `json:"total_tokens"`
	PromptCacheHitTokens     int `json:"prompt_cache_hit_tokens,omitempty"`
	CacheCreationInputTokens int `json:"cache_creation_input_tokens,omitempty"`
	PromptTokensDetails      struct {
		CachedTokens     int `json:"cached_tokens"`
		CacheWriteTokens int `json:"cache_write_tokens,omitempty"`
		AudioTokens      int `json:"audio_tokens,omitempty"`
	} `json:"prompt_tokens_details"`
	CompletionTokensDetails struct {
		ReasoningTokens          int `json:"reasoning_tokens"`
		AudioTokens              int `json:"audio_tokens"`
		AcceptedPredictionTokens int `json:"accepted_prediction_tokens"`
		RejectedPredictionTokens int `json:"rejected_prediction_tokens"`
	} `json:"completion_tokens_details"`
	CostDetails struct {
		UpstreamInferencePromptCost      *float64 `json:"upstream_inference_prompt_cost,omitempty"`
		UpstreamInferenceCompletionsCost *float64 `json:"upstream_inference_completions_cost,omitempty"`
	} `json:"cost_details,omitempty"`
}

// ChatCompletionResponse is a response to a chat request.
type ChatCompletionResponse struct {
	ID                string                  `json:"id,omitempty"`
	Created           int64                   `json:"created,omitempty"`
	Choices           []*ChatCompletionChoice `json:"choices,omitempty"`
	Model             string                  `json:"model,omitempty"`
	Object            string                  `json:"object,omitempty"`
	Usage             ChatUsage               `json:"usage,omitempty"`
	SystemFingerprint string                  `json:"system_fingerprint"`
	Error             *providerError          `json:"error,omitempty"`
	BaseResp          json.RawMessage         `json:"base_resp,omitempty"`
	UsageLost         bool                    `json:"-"`
	flatError
}

func (r *ChatCompletionResponse) providerError() error {
	if err := cmp.Or(r.Error.asError(), miniMaxError(r.BaseResp), r.asError(r.Object)); err != nil {
		return err
	}
	for _, choice := range r.Choices {
		if err := choice.Error.asError(); err != nil {
			return err
		}
		if slices.Contains(interruptedFinishReasons, choice.FinishReason) {
			return fmt.Errorf("%w: finish_reason %q", llms.ErrStreamFailed, choice.FinishReason)
		}
	}
	return nil
}

type Usage struct {
	PromptTokens             int `json:"prompt_tokens"`
	CompletionTokens         int `json:"completion_tokens"`
	TotalTokens              int `json:"total_tokens"`
	PromptCacheHitTokens     int `json:"prompt_cache_hit_tokens,omitempty"`
	CacheCreationInputTokens int `json:"cache_creation_input_tokens,omitempty"`
	PromptTokensDetails      struct {
		CachedTokens     int `json:"cached_tokens"`
		CacheWriteTokens int `json:"cache_write_tokens,omitempty"`
		AudioTokens      int `json:"audio_tokens"`
	} `json:"prompt_tokens_details"`
	CompletionTokensDetails struct {
		ReasoningTokens          int `json:"reasoning_tokens"`
		AudioTokens              int `json:"audio_tokens"`
		AcceptedPredictionTokens int `json:"accepted_prediction_tokens"`
		RejectedPredictionTokens int `json:"rejected_prediction_tokens"`
	} `json:"completion_tokens_details"`
	CostDetails struct {
		UpstreamInferencePromptCost      *float64 `json:"upstream_inference_prompt_cost,omitempty"`
		UpstreamInferenceCompletionsCost *float64 `json:"upstream_inference_completions_cost,omitempty"`
	} `json:"cost_details,omitempty"`
}

// StreamedToolCall is a call to a tool.
type StreamedToolCall struct {
	Index    *int         `json:"index,omitempty"`
	ID       string       `json:"id,omitempty"`
	Type     ToolType     `json:"type"`
	Function ToolFunction `json:"function,omitempty"`
}

type StreamedChatResponseChunkDelta struct {
	Role         string        `json:"role,omitempty"`
	Content      string        `json:"content,omitempty"`
	FunctionCall *FunctionCall `json:"function_call,omitempty"`
	// ToolCalls is a list of tools that were called in the message.
	ToolCalls        []*StreamedToolCall `json:"tool_calls,omitempty"`
	ReasoningContent string              `json:"reasoning_content,omitempty"`
	// Fallback field for reasoning content (it depends on the model and the provider)
	Reasoning string `json:"reasoning,omitempty"`
	// Refusal streams in when the model declines under Structured Outputs; it must
	// be accumulated and surfaced separately from Content, never validated as JSON.
	Refusal string `json:"refusal,omitempty"`

	ThinkingBlocks []ThinkingBlock          `json:"thinking_blocks,omitempty"`
	ReasoningItems []ResponsesReasoningItem `json:"reasoning_items,omitempty"`

	contentErr error
}

func (d *StreamedChatResponseChunkDelta) UnmarshalJSON(data []byte) error {
	type fields StreamedChatResponseChunkDelta
	var delta struct {
		fields
		Content json.RawMessage `json:"content"`
	}
	_ = json.Unmarshal(data, &delta)
	text, thinking, err := decodeContent(delta.Content)
	*d = StreamedChatResponseChunkDelta(delta.fields)
	d.Content, d.contentErr = text, err
	if d.ReasoningContent == "" {
		d.ReasoningContent = thinking
	}
	return nil
}

// StreamedChatResponseChunk is a chunk from the stream.
type StreamedChatResponseChunk struct {
	Index        int                             `json:"index"`
	FinishReason FinishReason                    `json:"finish_reason,omitempty"`
	Delta        *StreamedChatResponseChunkDelta `json:"delta,omitempty"`
	Error        *providerError                  `json:"error,omitempty"`
}

// StreamedChatResponsePayload is a SSE paylaod from the stream.
type StreamedChatResponsePayload struct {
	ID                string                      `json:"id,omitempty"`
	Created           float64                     `json:"created,omitempty"`
	Model             string                      `json:"model,omitempty"`
	Object            string                      `json:"object,omitempty"`
	Choices           []StreamedChatResponseChunk `json:"choices,omitempty"`
	SystemFingerprint string                      `json:"system_fingerprint"`
	// An optional field that will only be present when you set stream_options: {"include_usage": true} in your request.
	// When present, it contains a null value except for the last chunk which contains the token usage statistics
	// for the entire request.
	Usage      *Usage          `json:"usage,omitempty"`
	ErrorEvent *providerError  `json:"error,omitempty"`
	BaseResp   json.RawMessage `json:"base_resp,omitempty"`
	Error      error           `json:"-"` // use for error handling only
	flatError
	final   bool
	readErr error
}

// flatError is a failure that is the whole object, {"object":"error","message":…}, the
// way Mistral and vLLM write one.
type flatError struct {
	Message json.RawMessage `json:"message,omitempty"`
	Type    json.RawMessage `json:"type,omitempty"`
	Code    json.RawMessage `json:"code,omitempty"`
}

func (e flatError) asError(object string) error {
	if object != "error" {
		return nil
	}
	return &llms.StreamError{Message: errorCode(e.Message), Type: errorCode(e.Type), Code: errorCode(e.Code)}
}

type providerError struct {
	Message  string          `json:"message"`
	Type     string          `json:"type"`
	Code     json.RawMessage `json:"code"`
	Metadata struct {
		Raw json.RawMessage `json:"raw"`
	} `json:"metadata"`
}

// said adds the words of the provider behind OpenRouter, whose own message is the same for
// every refusal of one.
func (e *providerError) said() string {
	raw := errorCode(e.Metadata.Raw)
	if raw == "" {
		return e.Message
	}
	var behind struct {
		Error providerError `json:"error"`
	}
	_ = json.Unmarshal([]byte(raw), &behind)
	return e.Message + ": " + cmp.Or(behind.Error.said(), raw)
}

func (e *providerError) UnmarshalJSON(data []byte) error {
	var value any
	if err := json.Unmarshal(data, &value); err != nil || saysNothing(value) {
		return err
	}
	if message, isText := value.(string); isText {
		e.Message = message
		return nil
	}
	type object providerError
	_ = json.Unmarshal(data, (*object)(e))
	e.Message = cmp.Or(e.Message, string(data))
	return nil
}

func saysNothing(value any) bool {
	switch value := value.(type) {
	case map[string]any:
		for _, field := range value {
			if !saysNothing(field) {
				return false
			}
		}
		return true
	case []any:
		return len(value) == 0
	}
	return value == nil || value == "" || value == false || value == 0.0
}

func (e *providerError) asError() error {
	if e == nil || e.Message == "" {
		return nil
	}
	return &llms.StreamError{Message: e.said(), Type: e.Type, Code: errorCode(e.Code)}
}

func miniMaxError(baseResp json.RawMessage) error {
	var status struct {
		Code    json.RawMessage `json:"status_code"`
		Message string          `json:"status_msg"`
	}
	_ = json.Unmarshal(baseResp, &status)
	code := errorCode(status.Code)
	if code == "" || code == "0" {
		return nil
	}
	return &llms.StreamError{Message: status.Message, Code: code}
}

func errorCode(raw json.RawMessage) string {
	var text string
	if err := json.Unmarshal(raw, &text); err != nil {
		return string(raw)
	}
	return text
}

// FunctionDefinition is a definition of a function that can be called by the model.
type FunctionDefinition struct {
	// Name is the name of the function.
	Name string `json:"name"`
	// Description is a description of the function.
	Description string `json:"description,omitempty"`
	// Parameters is a list of parameters for the function.
	Parameters any `json:"parameters"`
	// Strict is a flag to enable structured output mode.
	Strict bool `json:"strict,omitempty"`

	CacheControl *CacheControl `json:"cache_control,omitempty"`
}

type PromptCacheOptions struct {
	Mode string `json:"mode,omitempty"`
}

type CacheControl struct {
	Type string `json:"type"`
	TTL  string `json:"ttl,omitempty"`
}

type CachedText struct {
	llms.TextContent
	CacheControl *CacheControl
}

func (c CachedText) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Type         string        `json:"type"`
		Text         string        `json:"text"`
		CacheControl *CacheControl `json:"cache_control,omitempty"`
	}{"text", c.Text, c.CacheControl})
}

// FunctionCallBehavior is the behavior to use when calling functions.
type FunctionCallBehavior string

const (
	// FunctionCallBehaviorUnspecified is the empty string.
	FunctionCallBehaviorUnspecified FunctionCallBehavior = ""
	// FunctionCallBehaviorNone will not call any functions.
	FunctionCallBehaviorNone FunctionCallBehavior = "none"
	// FunctionCallBehaviorAuto will call functions automatically.
	FunctionCallBehaviorAuto FunctionCallBehavior = "auto"
)

// FunctionCall is a call to a function.
type FunctionCall struct {
	// Name is the name of the function to call.
	Name string `json:"name"`
	// Arguments is the set of arguments to pass to the function.
	Arguments string `json:"arguments"`
}

func (c *Client) createChat(ctx context.Context, payload *ChatRequest) (*ChatCompletionResponse, error) {
	if payload.StreamingFunc != nil {
		payload.Stream = true
		if payload.StreamOptions == nil {
			payload.StreamOptions = &StreamOptions{IncludeUsage: true}
		}
	}

	// Filter out internal metadata that shouldn't be sent to the API
	originalMetadata := payload.Metadata
	if payload.Metadata != nil {
		filteredMetadata := make(map[string]any)
		for k, v := range payload.Metadata {
			// Skip internal openai: prefixed metadata fields
			if !strings.HasPrefix(k, "openai:") {
				filteredMetadata[k] = v
			}
		}
		if len(filteredMetadata) > 0 {
			payload.Metadata = filteredMetadata
		} else {
			payload.Metadata = nil
		}
	}

	payloadBytes, err := json.Marshal(payload)

	// Restore original metadata
	payload.Metadata = originalMetadata

	if err != nil {
		return nil, err
	}

	if payloadBytes, err = mergeExtraBody(payloadBytes, payload.ExtraBody); err != nil {
		return nil, err
	}

	// Build request
	body := bytes.NewReader(payloadBytes)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.buildURL("/chat/completions", payload.Model), body)
	if err != nil {
		return nil, vendorerr.Unsent(err)
	}

	c.setHeaders(req)

	// Send request
	r, err := c.httpClient.Do(req)
	if err != nil {
		return nil, sanitizeHTTPError(err)
	}
	defer r.Body.Close()

	if r.StatusCode != http.StatusOK {
		return nil, statusError(r)
	}
	answer := bufio.NewReader(r.Body)
	if payload.Stream && !startsJSONObject(answer) {
		r.Body = io.NopCloser(answer)
		return parseStreamingChatResponse(ctx, r, payload)
	}

	response, err := parseChatResponse(answer)
	if err != nil {
		_ = streaming.CallWithDone(ctx, payload.StreamingFunc)
		return nil, err
	}
	if err := response.providerError(); err != nil || !payload.Stream {
		_ = streaming.CallWithDone(ctx, payload.StreamingFunc)
		return response, err
	}
	return response, callWithWholeAnswer(ctx, response, payload.StreamingFunc)
}

// startsJSONObject tells an answer a host sent whole, whatever the request asked
// for, from a stream of events.
func startsJSONObject(answer *bufio.Reader) bool {
	for {
		first, err := answer.ReadByte()
		if err != nil {
			return false
		}
		if unicode.IsSpace(rune(first)) {
			continue
		}
		return answer.UnreadByte() == nil && first == '{'
	}
}

func callWithWholeAnswer(ctx context.Context, response *ChatCompletionResponse, callback streaming.Callback) error {
	defer streaming.CallWithDone(ctx, callback) //nolint:errcheck

	for _, choice := range response.Choices {
		if err := callWithText(ctx, callback, choice.Message.ReasoningContent, choice.Message.Content); err != nil {
			return err
		}
		for _, call := range choice.Message.ToolCalls {
			if err := callWithToolCall(ctx, callback, call.ID, call.Function.Name, call.Function.Arguments); err != nil {
				return err
			}
		}
	}
	return nil
}

func callWithText(ctx context.Context, callback streaming.Callback, thought, text string) error {
	if err := streaming.CallWithReasoning(ctx, callback, &reasoning.ContentReasoning{Content: thought}); err != nil {
		return fmt.Errorf("streaming reasoning func returned an error: %w", err)
	}
	if err := streaming.CallWithText(ctx, callback, text); err != nil {
		return fmt.Errorf("streaming text func returned an error: %w", err)
	}
	return nil
}

func callWithToolCall(ctx context.Context, callback streaming.Callback, id, name, arguments string) error {
	if id == "" || name == "" {
		return nil
	}
	if err := streaming.CallWithToolCall(ctx, callback, streaming.NewToolCall(id, name, arguments)); err != nil {
		return fmt.Errorf("streaming tool call func returned an error: %w", err)
	}
	return nil
}

func mergeExtraBody(payload []byte, extraBody map[string]any) ([]byte, error) {
	if len(extraBody) == 0 {
		return payload, nil
	}
	extra, err := json.Marshal(extraBody)
	if err != nil {
		return nil, err
	}
	return mergeJSON(payload, extra)
}

// MergedValue merges extra over base the way mergeExtraBody does on the wire.
func MergedValue(base, extra any) any {
	baseJSON, err := json.Marshal(base)
	if err != nil {
		return extra
	}
	extraJSON, err := json.Marshal(extra)
	if err != nil {
		return extra
	}
	merged, err := mergeJSON(baseJSON, extraJSON)
	if err != nil {
		return extra
	}
	var value any
	if err := json.Unmarshal(merged, &value); err != nil {
		return extra
	}
	return value
}

func mergeJSON(base, extra json.RawMessage) (json.RawMessage, error) {
	baseFields, baseIsObject := jsonObject(base)
	extraFields, extraIsObject := jsonObject(extra)
	if !baseIsObject || !extraIsObject || selectsAnotherVariant(baseFields, extraFields) {
		return extra, nil
	}
	for key, value := range extraFields {
		if key == "schema" {
			baseFields[key] = value
			continue
		}
		merged, err := mergeJSON(baseFields[key], value)
		if err != nil {
			return nil, err
		}
		baseFields[key] = merged
	}
	return json.Marshal(baseFields)
}

func selectsAnotherVariant(base, extra map[string]json.RawMessage) bool {
	baseType, baseTyped := base["type"]
	extraType, extraTyped := extra["type"]
	return baseTyped && extraTyped && !bytes.Equal(baseType, extraType)
}

func jsonObject(value json.RawMessage) (map[string]json.RawMessage, bool) {
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(value, &fields); err != nil || fields == nil {
		return nil, false
	}
	return fields, true
}

func parseChatResponse(body io.Reader) (*ChatCompletionResponse, error) {
	var response ChatCompletionResponse
	err := json.NewDecoder(body).Decode(&response)
	if len(response.Choices) > 0 {
		err = exceptMistyped(err)
	}
	if err != nil {
		return nil, fmt.Errorf("error decoding response: %w", err)
	}

	response.Choices = slices.DeleteFunc(response.Choices, func(choice *ChatCompletionChoice) bool {
		return choice == nil || choice.Delta != nil && reflect.ValueOf(choice.Message).IsZero()
	})

	// Try to restore reasoning content (some model providers don't return reasoning content)
	for _, choice := range response.Choices {
		choice.Message.ToolCalls = slices.DeleteFunc(choice.Message.ToolCalls, func(call ToolCall) bool {
			return call.ID == "" && call.Function.Name == ""
		})
		for i := range choice.Message.ToolCalls {
			choice.Message.ToolCalls[i].ID = cmp.Or(choice.Message.ToolCalls[i].ID, toolcall.NewID())
		}
		if choice.Message.ReasoningContent == "" {
			choice.Message.ReasoningContent = choice.Message.Reasoning
		}
		if choice.Message.ReasoningContent == "" {
			split := reasoning.SplitContent
			if choice.FinishReason == FinishReasonLength {
				split = reasoning.SplitCutContent
			}
			choice.Message.ReasoningContent, choice.Message.Content = split(choice.Message.Content)
		}
	}

	return &response, nil
}

const (
	initialStreamBuffer = 64 * 1024
	maxStreamLine       = 8 * 1024 * 1024
	maxStreamIndex      = 1023
)

func parseStreamingChatResponse(
	ctx context.Context,
	r *http.Response,
	payload *ChatRequest,
) (*ChatCompletionResponse, error) {
	// Parse response
	scanner := bufio.NewScanner(r.Body)
	scanner.Buffer(make([]byte, 0, initialStreamBuffer), maxStreamLine)
	responseChan := make(chan StreamedChatResponsePayload)

	producerCtx, stopProducer := context.WithCancel(ctx)
	defer stopProducer()

	go func() {
		defer close(responseChan)
		for scanner.Scan() {
			// Check if context is cancelled
			select {
			case <-producerCtx.Done():
				return
			default:
			}

			line := scanner.Text()
			if line == "" {
				continue
			}

			// Skip SSE comment lines (any line starting with ':')
			// According to SSE spec: https://www.w3.org/TR/eventsource/
			// "Lines that start with a U+003A COLON character (:) are comments"
			if strings.HasPrefix(line, ":") {
				continue
			}

			// Only process lines that start with "data:"
			if !strings.HasPrefix(line, "data:") {
				// Skip any other non-data lines (like event:, id:, retry:, etc.)
				continue
			}

			data := strings.TrimPrefix(line, "data:") // here use `data:` instead of `data: ` for compatibility
			data = strings.TrimSpace(data)
			for data != "" {
				if data == "[DONE]" {
					select {
					case <-producerCtx.Done():
					case responseChan <- StreamedChatResponsePayload{final: true}:
					}
					return
				}
				if !looksLikeJSONObject(data) {
					break
				}

				var streamPayload StreamedChatResponsePayload
				rest, ok := decodeEvent(data, &streamPayload)
				if !ok {
					break
				}
				data = rest
				streamPayload.Error = cmp.Or(streamPayload.ErrorEvent.asError(), miniMaxError(streamPayload.BaseResp),
					streamPayload.asError(streamPayload.Object))

				// Non-blocking send with context check
				select {
				case <-producerCtx.Done():
					return
				case responseChan <- streamPayload:
				}
				if streamPayload.Error != nil {
					return
				}
			}
		}
		if err := scanner.Err(); err != nil {
			select {
			case <-producerCtx.Done():
			case responseChan <- StreamedChatResponsePayload{readErr: fmt.Errorf("error reading streaming response: %w", err)}:
			}
		}
	}()

	// Combine response
	return combineStreamingChatResponse(ctx, payload, responseChan)
}

// looksLikeJSONObject must not parse the chunk: whether it really parses is
// answered by the decode that follows.
func looksLikeJSONObject(data string) bool {
	return strings.HasPrefix(data, "{")
}

// unreadable hides the type of err from exceptMistyped: what the model said is no field to
// go on without.
func unreadable(field string, err error) error {
	return fmt.Errorf("unreadable %s: %s", field, err.Error())
}

// exceptMistyped drops the error of a field of another type than the documented one, such
// as a number sent as a string: it costs only itself.
func exceptMistyped(err error) error {
	var mistyped *json.UnmarshalTypeError
	if errors.As(err, &mistyped) && mistyped.Field != "" {
		return nil
	}
	return err
}

// decodeEvent keeps what it can of an event. The rest of the line may hold the next one.
func decodeEvent(data string, event any) (rest string, ok bool) {
	decoder := json.NewDecoder(strings.NewReader(data))
	if err := exceptMistyped(decoder.Decode(event)); err != nil {
		return "", false
	}
	rest = strings.TrimSpace(data[decoder.InputOffset():])
	return strings.TrimSpace(strings.TrimPrefix(rest, "data:")), true
}

//nolint:gocognit,cyclop
func combineStreamingChatResponse(
	ctx context.Context,
	payload *ChatRequest,
	responseChan chan StreamedChatResponsePayload,
) (*ChatCompletionResponse, error) {
	defer streaming.CallWithDone(ctx, payload.StreamingFunc) //nolint:errcheck

	var (
		response ChatCompletionResponse
		accums   []*streamedText
	)

	var (
		streamErr error
		readErr   error
		completed bool
		usageSeen bool
	)

DoStream:
	for streamResponse := range responseChan {
		if streamResponse.final {
			completed = true
			continue
		}
		if streamResponse.readErr != nil {
			readErr = streamResponse.readErr
			continue
		}
		updateChatUsage(&response.Usage, streamResponse.Usage)
		if counts := streamResponse.Usage; counts != nil {
			usageSeen = usageSeen || counts.PromptTokens+counts.CompletionTokens+counts.TotalTokens > 0
		}

		if streamResponse.Error != nil {
			streamErr = streamResponse.Error
			break DoStream
		}
		if len(streamResponse.Choices) == 0 {
			continue
		}

		for _, choice := range streamResponse.Choices {
			if choice.Index < 0 || choice.Index > maxStreamIndex {
				streamErr = fmt.Errorf("%w: invalid choice index %d", llms.ErrStreamFailed, choice.Index)
				break DoStream
			}
			if streamErr = choice.Error.asError(); streamErr != nil {
				break DoStream
			}
			// Grow response.Choices slice to the length of the streamResponse.Choices
			for idx := range choice.Index + 1 {
				if len(response.Choices) <= idx {
					response.Choices = append(response.Choices, &ChatCompletionChoice{})
					accums = append(accums, &streamedText{splitter: reasoning.NewChunkContentSplitter()})
				}
			}
			// Get current updatable values
			responseChoice := response.Choices[choice.Index]

			if choice.FinishReason != "" { // Update to last non-empty finish reason
				responseChoice.FinishReason = choice.FinishReason
			}
			if choice.Delta == nil { // Unexpected case, skip
				continue
			}
			if choice.Delta.contentErr != nil {
				streamErr = fmt.Errorf("%w: unreadable content: %w", llms.ErrStreamFailed, choice.Delta.contentErr)
				break DoStream
			}

			accum := accums[choice.Index]
			content, reasoningContent := accum.split(choice.Delta)
			accum.content.WriteString(content)
			accum.reasoningContent.WriteString(reasoningContent)
			accum.refusal.WriteString(choice.Delta.Refusal)
			accum.addThinkingBlocks(choice.Delta.ThinkingBlocks)
			accum.reasoningItems = append(accum.reasoningItems, choice.Delta.ReasoningItems...)

			if streamErr = callWithText(ctx, payload.StreamingFunc, reasoningContent, content); streamErr != nil {
				break DoStream
			}

			if choice.Delta.FunctionCall != nil {
				functionCall := choice.Delta.FunctionCall
				updateFunctionCall(&responseChoice.Message, functionCall)
			}

			for i, toolCall := range choice.Delta.ToolCalls {
				if toolCall == nil {
					continue
				}
				if i > 0 && toolCall.Index == nil && toolCall.Function.Name != "" && lastIsWhole(responseChoice.Message.ToolCalls, toolCall) {
					responseChoice.Message.ToolCalls = append(responseChoice.Message.ToolCalls, ToolCall{})
				}
				if toolCall.Index != nil && (*toolCall.Index < 0 || *toolCall.Index > maxStreamIndex) {
					streamErr = fmt.Errorf("%w: invalid tool call index %d", llms.ErrStreamFailed, *toolCall.Index)
					break DoStream
				}
				accum.updateToolCall(&responseChoice.Message, toolCall)

				streamErr = callWithToolCall(ctx, payload.StreamingFunc, toolCall.ID, toolCall.Function.Name, toolCall.Function.Arguments)
				if streamErr != nil {
					break DoStream
				}
			}
		}
	}

	for idx, accum := range accums {
		text, thought := accum.endSplit()
		accum.content.WriteString(text)
		accum.reasoningContent.WriteString(thought)
		accum.flushInto(&response.Choices[idx].Message)
		if streamErr == nil {
			streamErr = callWithText(ctx, payload.StreamingFunc, thought, text)
		}
	}

	removeEmptyToolCalls(&response)
	for _, choice := range response.Choices {
		for i := range choice.Message.ToolCalls {
			call := &choice.Message.ToolCalls[i]
			if call.ID != "" {
				continue
			}
			call.ID = toolcall.NewID()
			if streamErr == nil {
				streamErr = callWithToolCall(ctx, payload.StreamingFunc, call.ID, call.Function.Name, call.Function.Arguments)
			}
		}
	}

	if streamErr == nil {
		streamErr = streamEndError(ctx, completed, readErr, &response)
		response.UsageLost = streamErr == nil && !completed && !usageSeen
	}

	return &response, streamErr
}

func streamEndError(ctx context.Context, completed bool, readErr error, response *ChatCompletionResponse) error {
	if err := response.providerError(); err != nil {
		return err
	}
	finished := len(response.Choices) > 0
	for _, choice := range response.Choices {
		if choice.FinishReason == "" || choice.FinishReason == FinishReasonNull {
			finished = false
		}
	}
	if completed || finished {
		return nil
	}
	return streamend.Incomplete(ctx, readErr)
}

// streamedText collects one choice's text across deltas.
type streamedText struct {
	splitter         reasoning.ChunkContentSplitter
	content          strings.Builder
	reasoningContent strings.Builder
	refusal          strings.Builder
	thinkingBlocks   []ThinkingBlock
	reasoningItems   []ResponsesReasoningItem
	// callAt holds where the call the server numbers so stands in the answer.
	callAt map[int]int
	// idsHold and idsChange are what the pieces have shown of the server: one id for all
	// pieces of a call, or an id for each.
	idsHold, idsChange bool
}

func (t *streamedText) addThinkingBlocks(blocks []ThinkingBlock) {
	for _, block := range blocks {
		if block.Type == "redacted_thinking" {
			t.thinkingBlocks = append(t.thinkingBlocks, block)
			continue
		}
		last := len(t.thinkingBlocks) - 1
		if last < 0 || t.thinkingBlocks[last].Type != "thinking" || t.thinkingBlocks[last].Signature != "" {
			t.thinkingBlocks = append(t.thinkingBlocks, ThinkingBlock{Type: "thinking"})
			last++
		}
		t.thinkingBlocks[last].Thinking += block.Thinking
		if block.Signature != "" {
			t.thinkingBlocks[last].Signature = block.Signature
		}
	}
}

func (t *streamedText) flushInto(msg *ChatMessage) {
	msg.Content = t.content.String()
	msg.ReasoningContent = t.reasoningContent.String()
	msg.Refusal = t.refusal.String()
	msg.ThinkingBlocks = t.thinkingBlocks
	msg.ReasoningItems = t.reasoningItems
}

func (t *streamedText) split(delta *StreamedChatResponseChunkDelta) (text, thought string) {
	own := cmp.Or(delta.ReasoningContent, delta.Reasoning)
	if own == "" {
		return t.splitter.Split(delta.Content)
	}
	text, thought = t.endSplit()
	t.splitter.KeepInnerTags(delta.Content)
	return text + delta.Content, thought + own
}

func (t *streamedText) endSplit() (text, thought string) {
	text, thought = t.splitter.Flush()
	if quoted := t.splitter.Quoted(); quoted != "" {
		_, taken, _ := strings.Cut(quoted, ">")
		kept := strings.TrimSuffix(t.reasoningContent.String()+thought, taken)
		t.reasoningContent.Reset()
		t.reasoningContent.WriteString(kept)
		text, thought = quoted, ""
	}
	return text, thought
}

func updateChatUsage(chatUsage *ChatUsage, streamUsage *Usage) {
	if streamUsage == nil || *streamUsage == (Usage{}) {
		return
	}

	chatUsage.CompletionTokens = streamUsage.CompletionTokens
	chatUsage.PromptTokens = streamUsage.PromptTokens
	chatUsage.TotalTokens = streamUsage.TotalTokens
	chatUsage.PromptTokensDetails.AudioTokens = streamUsage.PromptTokensDetails.AudioTokens
	chatUsage.PromptTokensDetails.CachedTokens = streamUsage.PromptTokensDetails.CachedTokens
	chatUsage.PromptTokensDetails.CacheWriteTokens = streamUsage.PromptTokensDetails.CacheWriteTokens
	chatUsage.PromptCacheHitTokens = streamUsage.PromptCacheHitTokens
	chatUsage.CacheCreationInputTokens = streamUsage.CacheCreationInputTokens
	chatUsage.CompletionTokensDetails.AudioTokens = streamUsage.CompletionTokensDetails.AudioTokens
	chatUsage.CompletionTokensDetails.AcceptedPredictionTokens = streamUsage.CompletionTokensDetails.AcceptedPredictionTokens
	chatUsage.CompletionTokensDetails.RejectedPredictionTokens = streamUsage.CompletionTokensDetails.RejectedPredictionTokens
	chatUsage.CompletionTokensDetails.ReasoningTokens = streamUsage.CompletionTokensDetails.ReasoningTokens
	chatUsage.CostDetails.UpstreamInferencePromptCost = streamUsage.CostDetails.UpstreamInferencePromptCost
	chatUsage.CostDetails.UpstreamInferenceCompletionsCost = streamUsage.CostDetails.UpstreamInferenceCompletionsCost
}

func updateFunctionCall(message *ChatMessage, functionCall *FunctionCall) {
	if message.FunctionCall == nil {
		message.FunctionCall = functionCall
	} else {
		message.FunctionCall.Arguments += functionCall.Arguments
	}
}

func (t *streamedText) updateToolCall(message *ChatMessage, delta *StreamedToolCall) {
	position := len(message.ToolCalls) - 1
	if delta.Index != nil {
		position = t.placeOf(message, delta)
	} else if opensCall(message.ToolCalls, delta) {
		message.ToolCalls = append(message.ToolCalls, ToolCall{})
		position++
	}
	if position < 0 {
		return // a piece that names nothing, ahead of every call
	}

	call := &message.ToolCalls[position]
	isHeard := call.ID != "" && call.Function.Name != ""
	if delta.Function.Name == "" || delta.ID == "" && call.ID != "" {
		call.Function.Arguments += delta.Function.Arguments
	} else {
		whole := withMoreArguments(call.Function.Arguments, delta.Function.Arguments)
		delta.Function.Arguments = whole[len(call.Function.Arguments):]
		call.Function.Arguments = whole
	}
	call.ID = cmp.Or(call.ID, delta.ID)
	call.Type = cmp.Or(call.Type, delta.Type)
	call.Function.Name = cmp.Or(call.Function.Name, delta.Function.Name)
	if !isHeard {
		delta.Function.Arguments = call.Function.Arguments
	}
	delta.ID, delta.Type, delta.Function.Name = call.ID, call.Type, call.Function.Name
}

// placeOf returns the position of a numbered call. A server that numbers every call 0 opens
// the next one under a number that is taken.
func (t *streamedText) placeOf(message *ChatMessage, delta *StreamedToolCall) int {
	number := *delta.Index
	position, taken := t.callAt[number]
	if taken && t.goesOn(message.ToolCalls[position], delta) {
		t.idsChange = true
		return position
	}
	if taken && !opensCall(message.ToolCalls[position:position+1], delta) {
		t.idsHold = true
		return position
	}
	position = number
	for _, other := range t.callAt {
		if taken || other == number {
			position = len(message.ToolCalls)
		}
	}
	for len(message.ToolCalls) <= position {
		message.ToolCalls = append(message.ToolCalls, ToolCall{})
	}
	if t.callAt == nil {
		t.callAt = map[int]int{}
	}
	t.callAt[number] = position
	return position
}

func (t *streamedText) goesOn(call ToolCall, delta *StreamedToolCall) bool {
	if t.idsHold || call.Function.Name != delta.Function.Name || !differ(call.ID, delta.ID) {
		return false
	}
	arrived, chunk := call.Function.Arguments, delta.Function.Arguments
	isOpen := arrived != "" && !isWhole(arrived)
	if chunk == "" {
		return isOpen || t.idsChange
	}
	return isOpen && (strings.HasPrefix(chunk, arrived) || !isClosed(chunk) || isBegun(arrived+chunk))
}

func isClosed(arguments string) bool {
	text := strings.TrimSpace(arguments)
	return strings.HasPrefix(text, "{") && strings.HasSuffix(text, "}")
}

func isBegun(arguments string) bool {
	err := json.NewDecoder(strings.NewReader(arguments)).Decode(new(json.RawMessage))
	return err == nil || errors.Is(err, io.ErrUnexpectedEOF)
}

// isWhole parses an object only once it is closed: a call grows by pieces of a few bytes.
func isWhole(arguments string) bool {
	text := strings.TrimSpace(arguments)
	return (!strings.HasPrefix(text, "{") || strings.HasSuffix(text, "}")) && json.Valid([]byte(text))
}

func lastIsWhole(calls []ToolCall, next *StreamedToolCall) bool {
	if len(calls) == 0 {
		return true
	}
	arrived := calls[len(calls)-1].Function.Arguments
	return isWhole(arrived) || arrived == "" && next.Function.Arguments == ""
}

func namesAnother(call ToolCall, delta *StreamedToolCall) bool {
	return delta.Function.Name != "" && differ(call.ID, delta.ID) || differ(call.Function.Name, delta.Function.Name)
}

func opensCall(calls []ToolCall, delta *StreamedToolCall) bool {
	if len(calls) == 0 {
		return delta.ID != "" || delta.Function.Name != ""
	}
	last := calls[len(calls)-1]
	if namesAnother(last, delta) {
		return true
	}
	if delta.ID != "" || delta.Function.Name == "" || !isWhole(last.Function.Arguments) {
		return false
	}
	return !isWhole(withMoreArguments(last.Function.Arguments, delta.Function.Arguments))
}

func differ(arrived, chunk string) bool {
	return arrived != "" && chunk != "" && arrived != chunk
}

// withMoreArguments adds a chunk of a provider that names the call in each of them:
// some send the next piece, others all the arguments so far or the whole call again.
func withMoreArguments(arrived, chunk string) string {
	if strings.HasPrefix(chunk, arrived) {
		return chunk
	}
	return arrived + chunk
}

func dropUnfinishedToolCalls(response *ChatCompletionResponse) {
	for _, choice := range response.Choices {
		choice.Message.ToolCalls = slices.DeleteFunc(choice.Message.ToolCalls, func(toolCall ToolCall) bool {
			return !json.Valid([]byte(toolCall.Function.Arguments))
		})
		if call := choice.Message.FunctionCall; call != nil && !json.Valid([]byte(call.Arguments)) {
			choice.Message.FunctionCall = nil
		}
	}
}

func removeEmptyToolCalls(response *ChatCompletionResponse) {
	for _, choice := range response.Choices {
		if len(choice.Message.ToolCalls) == 0 {
			continue
		}
		toolCalls := make([]ToolCall, 0, len(choice.Message.ToolCalls))
		for _, toolCall := range choice.Message.ToolCalls {
			if toolCall.ID == "" && toolCall.Function.Name == "" {
				continue
			}
			toolCalls = append(toolCalls, toolCall)
		}
		choice.Message.ToolCalls = toolCalls
	}
}

func (u *ChatUsage) CachedInputTokens() int {
	if u.PromptTokensDetails.CachedTokens > 0 {
		return u.PromptTokensDetails.CachedTokens
	}
	return u.PromptCacheHitTokens
}

func (u *ChatUsage) CacheWriteInputTokens() int {
	if u.PromptTokensDetails.CacheWriteTokens > 0 {
		return u.PromptTokensDetails.CacheWriteTokens
	}
	return u.CacheCreationInputTokens
}
