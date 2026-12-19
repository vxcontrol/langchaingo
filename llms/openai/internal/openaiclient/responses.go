package openaiclient

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"

	"github.com/vxcontrol/langchaingo/internal/streamend"
	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

type ResponsesRequest struct {
	Model           string              `json:"model"`
	Input           []any               `json:"input"`
	MaxOutputTokens *int                `json:"max_output_tokens,omitempty"`
	Temperature     *float64            `json:"temperature,omitempty"`
	TopP            *float64            `json:"top_p,omitempty"`
	Reasoning       *ResponsesReasoning `json:"reasoning,omitempty"`
	Tools           []ResponsesTool     `json:"tools,omitempty"`
	ToolChoice      any                 `json:"tool_choice,omitempty"`
	Text            *ResponsesText      `json:"text,omitempty"`
	Store           bool                `json:"store"`
	Stream          bool                `json:"stream,omitempty"`
	Metadata        map[string]any      `json:"metadata,omitempty"`

	PromptCacheKey     string              `json:"prompt_cache_key,omitempty"`
	PromptCacheOptions *PromptCacheOptions `json:"prompt_cache_options,omitempty"`

	ExtraBody     map[string]any     `json:"-"`
	StreamingFunc streaming.Callback `json:"-"`
}

type ResponsesReasoning struct {
	Effort string `json:"effort,omitempty"`
}

type ResponsesTool struct {
	Type        string `json:"type"`
	Name        string `json:"name"`
	Description string `json:"description,omitempty"`
	Parameters  any    `json:"parameters"`
	Strict      bool   `json:"strict"`
}

type ResponsesText struct {
	Format    *ResponsesFormat `json:"format,omitempty"`
	Verbosity string           `json:"verbosity,omitempty"`
}

type ResponsesFormat struct {
	Type        string          `json:"type"`
	Name        string          `json:"name,omitempty"`
	Description string          `json:"description,omitempty"`
	Schema      json.RawMessage `json:"schema,omitempty"`
	Strict      *bool           `json:"strict,omitempty"`
}

type ResponsesMessage struct {
	Type    string `json:"type"`
	Role    string `json:"role"`
	Content any    `json:"content"`
	Phase   string `json:"phase,omitempty"`
}

type ResponsesInputPart struct {
	Type     string `json:"type"`
	Text     string `json:"text,omitempty"`
	ImageURL string `json:"image_url,omitempty"`
	Detail   string `json:"detail,omitempty"`
}

type ResponsesFunctionCall struct {
	Type      string `json:"type"`
	CallID    string `json:"call_id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type ResponsesFunctionCallOutput struct {
	Type   string `json:"type"`
	CallID string `json:"call_id"`
	Output string `json:"output"`
}

type ResponsesReasoningItem struct {
	Type             string             `json:"type"`
	ID               string             `json:"id"`
	Summary          []ResponsesSummary `json:"summary"`
	EncryptedContent string             `json:"encrypted_content,omitempty"`
}

func (i ResponsesReasoningItem) Text() string {
	return summaryText(i.Summary)
}

func summaryText(parts []ResponsesSummary) string {
	var text strings.Builder
	for _, part := range parts {
		text.WriteString(part.Text)
	}
	return text.String()
}

type ResponsesSummary struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type ResponsesResponse struct {
	ID                string                `json:"id"`
	Model             string                `json:"model"`
	Status            string                `json:"status"`
	Error             *providerError        `json:"error"`
	IncompleteDetails *ResponsesIncomplete  `json:"incomplete_details"`
	Output            []ResponsesOutputItem `json:"output"`
	Usage             *ResponsesUsage       `json:"usage"`
}

type ResponsesIncomplete struct {
	Reason string `json:"reason"`
}

type ResponsesOutputItem struct {
	Type             string                   `json:"type"`
	ID               string                   `json:"id"`
	Status           string                   `json:"status,omitempty"`
	Phase            string                   `json:"phase,omitempty"`
	Content          []ResponsesOutputContent `json:"content,omitempty"`
	Summary          []ResponsesSummary       `json:"summary,omitempty"`
	EncryptedContent string                   `json:"encrypted_content,omitempty"`
	CallID           string                   `json:"call_id,omitempty"`
	Name             string                   `json:"name,omitempty"`
	Arguments        string                   `json:"arguments,omitempty"`
}

type ResponsesOutputContent struct {
	Type    string `json:"type"`
	Text    string `json:"text,omitempty"`
	Refusal string `json:"refusal,omitempty"`
}

type ResponsesUsage struct {
	InputTokens        int `json:"input_tokens"`
	InputTokensDetails struct {
		CachedTokens     int `json:"cached_tokens"`
		CacheWriteTokens int `json:"cache_write_tokens"`
	} `json:"input_tokens_details"`
	OutputTokens        int `json:"output_tokens"`
	OutputTokensDetails struct {
		ReasoningTokens int `json:"reasoning_tokens"`
	} `json:"output_tokens_details"`
	TotalTokens int `json:"total_tokens"`
}

func (r *ResponsesResponse) providerError() error {
	switch {
	case r.Error != nil:
		return r.Error.asError()
	case r.Status == "failed":
		return (&providerError{Message: "the response failed without a reason"}).asError()
	}
	return nil
}

func (c *Client) CreateResponse(ctx context.Context, payload *ResponsesRequest) (*ResponsesResponse, error) {
	payload.Stream = payload.StreamingFunc != nil
	metadata := payload.Metadata
	payload.Metadata = withoutInternalMetadata(metadata)
	payloadBytes, err := json.Marshal(payload)
	payload.Metadata = metadata
	if err != nil {
		return nil, err
	}
	if payloadBytes, err = mergeExtraBody(payloadBytes, payload.ExtraBody); err != nil {
		return nil, err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.buildURL("/responses", payload.Model), bytes.NewReader(payloadBytes))
	if err != nil {
		return nil, err
	}
	c.setHeaders(req)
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
		return parseResponsesStream(ctx, answer, payload.StreamingFunc)
	}
	var response ResponsesResponse
	if err := json.NewDecoder(answer).Decode(&response); err != nil {
		return nil, err
	}
	if err := response.providerError(); err != nil || !payload.Stream {
		return &response, err
	}
	return &response, callWithWholeAnswer(ctx, response.ChatResponse(), payload.StreamingFunc)
}

func withoutInternalMetadata(metadata map[string]any) map[string]any {
	kept := make(map[string]any, len(metadata))
	for key, value := range metadata {
		if !strings.HasPrefix(key, "openai:") {
			kept[key] = value
		}
	}
	if len(kept) == 0 {
		return nil
	}
	return kept
}

type responsesEvent struct {
	Type     string              `json:"type"`
	ItemID   string              `json:"item_id"`
	Delta    string              `json:"delta"`
	Item     ResponsesOutputItem `json:"item"`
	Response *ResponsesResponse  `json:"response"`
	Code     any                 `json:"code"`
	Message  string              `json:"message"`
	Error    *providerError      `json:"error"`
}

func parseResponsesStream(ctx context.Context, body io.Reader, callback streaming.Callback) (*ResponsesResponse, error) {
	scanner := bufio.NewScanner(body)
	scanner.Buffer(make([]byte, 0, initialStreamBuffer), maxStreamLine)
	defer streaming.CallWithDone(ctx, callback) //nolint:errcheck

	var final *ResponsesResponse
	arrived := streamedOutput{texts: map[int]*strings.Builder{}, started: map[string]int{}}
	for final == nil && scanner.Scan() {
		data, isData := strings.CutPrefix(scanner.Text(), "data:")
		data = strings.TrimSpace(data)
		if !isData || !looksLikeJSONObject(data) {
			continue
		}
		var event responsesEvent
		if json.Unmarshal([]byte(data), &event) != nil {
			continue
		}
		var err error
		switch event.Type {
		case "response.output_text.delta":
			arrived.text("message", event.ItemID, event.Delta)
			err = streaming.CallWithText(ctx, callback, event.Delta)
		case "response.reasoning_summary_text.delta":
			arrived.text("reasoning", event.ItemID, event.Delta)
			err = streaming.CallWithReasoningContent(ctx, callback, event.Delta)
		case "response.output_item.done":
			arrived.done(event.Item)
			if event.Item.Type == "function_call" {
				err = streaming.CallWithToolCall(ctx, callback,
					streaming.NewToolCall(event.Item.CallID, event.Item.Name, event.Item.Arguments))
			}
		case "response.completed", "response.incomplete", "response.failed":
			final = event.Response
		case "error":
			failure := event.Error
			if failure == nil {
				failure = &providerError{Message: event.Message, Code: event.Code}
			}
			return arrived.partial(), failure.asError()
		}
		if err != nil {
			return arrived.partial(), fmt.Errorf("streaming func returned an error: %w", err)
		}
	}
	if final == nil {
		return arrived.partial(), streamend.Incomplete(ctx, scanner.Err())
	}
	if partial := arrived.partial(); partial != nil && len(partial.Output) > len(final.Output) {
		final.Output = partial.Output
	}
	return final, final.providerError()
}

type streamedOutput struct {
	items   []ResponsesOutputItem
	texts   map[int]*strings.Builder
	started map[string]int
}

func (s *streamedOutput) text(kind, itemID, delta string) {
	idx, ok := s.started[itemID]
	if !ok {
		idx = len(s.items)
		s.started[itemID] = idx
		s.texts[idx] = &strings.Builder{}
		s.items = append(s.items, ResponsesOutputItem{Type: kind, ID: itemID})
	}
	if text := s.texts[idx]; text != nil {
		text.WriteString(delta)
	}
}

func (s *streamedOutput) done(item ResponsesOutputItem) {
	if idx, ok := s.started[item.ID]; ok {
		s.items[idx] = item
		delete(s.texts, idx)
		return
	}
	s.items = append(s.items, item)
}

func (s *streamedOutput) partial() *ResponsesResponse {
	if len(s.items) == 0 {
		return nil
	}
	output := slices.Clone(s.items)
	for idx, text := range s.texts {
		if output[idx].Type == "reasoning" {
			output[idx].Summary = []ResponsesSummary{{Type: "summary_text", Text: text.String()}}
			continue
		}
		output[idx].Content = []ResponsesOutputContent{{Type: "output_text", Text: text.String()}}
	}
	return &ResponsesResponse{Status: "in_progress", Output: output}
}

func (r *ChatRequest) ResponsesFormat() *ResponsesFormat {
	switch f := r.ResponseFormat; {
	case f == nil:
		return nil
	case f.raw != nil:
		return &ResponsesFormat{
			Type: "json_schema", Name: f.raw.Name, Description: f.raw.Description, Schema: f.raw.Schema, Strict: &f.raw.Strict,
		}
	case f.typed == nil || f.typed.Type == "text":
		return nil
	case f.typed.JSONSchema != nil:
		schema, err := json.Marshal(f.typed.JSONSchema.Schema)
		if err != nil {
			return nil
		}
		return &ResponsesFormat{Type: "json_schema", Name: f.typed.JSONSchema.Name, Schema: schema, Strict: &f.typed.JSONSchema.Strict}
	}
	return &ResponsesFormat{Type: r.ResponseFormat.typed.Type}
}

func (r *ResponsesResponse) ChatResponse() *ChatCompletionResponse {
	var text, refusal strings.Builder
	var calls []ToolCall
	var parts []llms.ContentPart
	var thoughts, pending []reasoning.Block
	beforeNext := func() *reasoning.ContentReasoning {
		group := reasoning.FromBlocks(pending)
		thoughts, pending = append(thoughts, pending...), nil
		return group
	}
	for _, item := range r.Output {
		switch item.Type {
		case "reasoning":
			pending = append(pending, reasoning.Block{
				ID: item.ID, Text: summaryText(item.Summary), Redacted: []byte(item.EncryptedContent), AfterToolCalls: len(calls),
			})
		case "message":
			var said strings.Builder
			for _, part := range item.Content {
				said.WriteString(part.Text)
				refusal.WriteString(part.Refusal)
			}
			text.WriteString(said.String())
			parts = append(parts, llms.TextContent{Text: said.String(), Phase: item.Phase, Reasoning: beforeNext()})
		case "function_call":
			if len(pending) > 0 {
				parts = append(parts, llms.TextContent{Reasoning: beforeNext()})
			}
			calls = append(calls, ToolCall{ID: item.CallID, Type: ToolTypeFunction, Function: ToolFunction{Name: item.Name, Arguments: item.Arguments}})
			parts = append(parts, llms.ToolCall{
				ID: item.CallID, Type: string(ToolTypeFunction), FunctionCall: &llms.FunctionCall{Name: item.Name, Arguments: item.Arguments},
			})
		}
	}
	if len(pending) > 0 {
		parts = append(parts, llms.TextContent{Reasoning: beforeNext()})
	}

	finish := FinishReasonStop
	switch {
	case r.Status == "in_progress" || r.Status == "failed" || r.Error != nil:
		finish = ""
	case r.IncompleteDetails != nil && r.IncompleteDetails.Reason == "max_output_tokens":
		finish = FinishReasonLength
	case r.IncompleteDetails != nil && r.IncompleteDetails.Reason == "content_filter":
		finish = FinishReasonContentFilter
	case len(calls) > 0:
		finish = FinishReasonToolCalls
	}
	chat := &ChatCompletionResponse{ID: r.ID, Model: r.Model, Choices: []*ChatCompletionChoice{{
		Message:      ChatMessage{Role: "assistant", Content: text.String(), Refusal: refusal.String(), ToolCalls: calls},
		FinishReason: finish,
		Reasoning:    reasoning.FromBlocks(thoughts),
		Parts:        parts,
	}}}
	if usage := r.Usage; usage != nil {
		chat.Usage.PromptTokens = usage.InputTokens
		chat.Usage.CompletionTokens = usage.OutputTokens
		chat.Usage.TotalTokens = usage.TotalTokens
		chat.Usage.PromptTokensDetails.CachedTokens = usage.InputTokensDetails.CachedTokens
		chat.Usage.PromptTokensDetails.CacheWriteTokens = usage.InputTokensDetails.CacheWriteTokens
		chat.Usage.CompletionTokensDetails.ReasoningTokens = usage.OutputTokensDetails.ReasoningTokens
	}
	return chat
}
