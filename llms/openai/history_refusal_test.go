package openai

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

func gatewayRefusing(t *testing.T, status int, body string) error {
	t.Helper()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(srv.Close)

	_, err := newUnitLLM(t, WithBaseURL(srv.URL), WithModel("anthropic/claude-opus-5-5")).
		GenerateContent(t.Context(), []llms.MessageContent{
			llms.TextParts(llms.ChatMessageTypeSystem, "rules"),
			llms.TextParts(llms.ChatMessageTypeHuman, "scan the host"),
			{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{
				llms.ToolCall{ID: "call_1", Type: "function", FunctionCall: &llms.FunctionCall{Name: "nmap", Arguments: `{}`}},
			}},
			{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{llms.ToolCallResponse{ToolCallID: "call_1", Name: "nmap", Content: "22/tcp open"}}},
			llms.TextParts(llms.ChatMessageTypeHuman, "go on"),
		})
	return err
}

func litellmWrapped(t *testing.T, anthropicMessage string) (body, message string) {
	t.Helper()

	type apiError struct {
		Type    string `json:"type"`
		Message string `json:"message"`
	}
	inner := jsonAsSent(t, struct {
		Type      string   `json:"type"`
		Error     apiError `json:"error"`
		RequestID string   `json:"request_id"`
	}{"error", apiError{"invalid_request_error", anthropicMessage}, "req_011CePEbLTUpNsaSgA74pmPX"})
	message = "litellm.BadRequestError: AnthropicException - " + inner +
		". Received Model Group=anthropic/claude-opus-5-5\nAvailable Model Group Fallbacks=None"
	return jsonAsSent(t, map[string]any{"error": map[string]any{"message": message, "type": nil, "param": nil, "code": "400"}}), message
}

func jsonAsSent(t *testing.T, v any) string {
	t.Helper()

	var buf strings.Builder
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	require.NoError(t, enc.Encode(v))
	return strings.TrimSuffix(buf.String(), "\n")
}

func TestAGatewaysHistoryRefusalIsTypedWithoutAPosition(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		anthropic string
		fault     llms.HistoryFault
	}{
		{
			"messages.1.content.0: Invalid `signature` in `thinking` block. The block is bound to a different conversation. " +
				"Remove the block, or set `thinking.block_binding.prefix_mismatch_behavior` to \"drop_block\".",
			llms.HistoryPrefixChanged,
		},
		{"messages.3.content.0: Invalid `signature` in `thinking` block", llms.HistorySignatureInvalid},
		{
			"messages.3.content.0: `thinking` or `redacted_thinking` blocks in the latest assistant message cannot be modified. " +
				"These blocks must remain as they were in the original response.",
			llms.HistoryThinkingModified,
		},
	} {
		body, message := litellmWrapped(t, tc.anthropic)
		err := gatewayRefusing(t, http.StatusBadRequest, body)

		var rejected *llms.ErrHistoryRejected
		require.ErrorAs(t, err, &rejected, tc.fault)
		require.Equal(t, tc.fault, rejected.Fault)
		require.Equal(t, -1, rejected.Message, "the gateway built the messages Claude names")
		require.EqualError(t, err, "API returned unexpected status code: 400: "+message)
	}
}

func TestAGatewaysTooLargeRequestIsAnOverflow(t *testing.T) {
	t.Parallel()

	body, message := litellmWrapped(t, "prompt is too long: 215000 tokens > 200000 maximum")
	err := gatewayRefusing(t, http.StatusBadRequest, body)
	var overflow *llms.ErrContextOverflow
	require.ErrorAs(t, err, &overflow)
	require.EqualError(t, err, "API returned unexpected status code: 400: "+message)

	err = gatewayRefusing(t, http.StatusRequestEntityTooLarge, "<html><body>413 Request Entity Too Large</body></html>")
	require.ErrorAs(t, err, &overflow)
	require.EqualError(t, err, "API returned unexpected status code: 413: <html><body>413 Request Entity Too Large</body></html>")
}

func TestARefusalWithoutABodyNamesTheAddressCalled(t *testing.T) {
	t.Parallel()

	for _, body := range []string{"", "  \n"} {
		err := gatewayRefusing(t, http.StatusBadGateway, body)
		require.Regexp(t, `^API returned unexpected status code: 502: POST http://127\.0\.0\.1:\d+/chat/completions$`, err.Error(), "body %q", body)
	}
}

func TestAGatewaysOtherRefusalKeepsItsPlainError(t *testing.T) {
	t.Parallel()

	body, message := litellmWrapped(t, "Thinking may not be enabled when tool_choice forces tool use.")
	err := gatewayRefusing(t, http.StatusBadRequest, body)

	var rejected *llms.ErrHistoryRejected
	var overflow *llms.ErrContextOverflow
	require.False(t, errors.As(err, &rejected))
	require.False(t, errors.As(err, &overflow))
	require.EqualError(t, err, "API returned unexpected status code: 400: "+message)
}

type refusingDoer struct {
	status      int
	contentType string
	body        string
}

func (d refusingDoer) Do(req *http.Request) (*http.Response, error) {
	return &http.Response{
		StatusCode: d.status,
		Header:     http.Header{"Content-Type": []string{d.contentType}},
		Body:       io.NopCloser(strings.NewReader(d.body)),
		Request:    req,
	}, nil
}

func TestReasoningOfAnotherResourceIsARefusedHistory(t *testing.T) {
	t.Parallel()

	const said = "The encrypted content for item rs_1 could not be verified. " +
		"Reason: Encrypted content organization_id did not match the target organization."
	refusal := `{"message":"` + said + `","type":"invalid_request_error","param":null,"code":"invalid_encrypted_content"}`
	wrapped := jsonAsSent(t, map[string]any{"error": map[string]any{
		"message": `litellm.BadRequestError: AzureException BadRequestError - {"error":` + refusal + `}`,
		"type":    "invalid_request_error", "param": nil, "code": "400",
	}})
	history := []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "scan the host"),
		{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{
			llms.TextPartWithReasoning("", &reasoning.ContentReasoning{Blocks: []reasoning.Block{{ID: "rs_1", Redacted: []byte("sealed")}}}),
			llms.ToolCall{ID: "call_1", Type: "function", FunctionCall: &llms.FunctionCall{Name: "lookup", Arguments: `{}`}},
		}},
		{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{llms.ToolCallResponse{ToolCallID: "call_1", Name: "lookup", Content: "22/tcp open"}}},
	}

	for name, answer := range map[string]refusingDoer{
		"the vendor's status": {http.StatusBadRequest, "application/json", `{"error":` + refusal + `}`},
		"a gateway's status":  {http.StatusBadRequest, "application/json", wrapped},
		"an event of a stream": {http.StatusOK, "text/event-stream",
			`data: {"type":"error","code":"invalid_encrypted_content","message":"` + said + `","param":null}` + "\n\n"},
		"a failed answer": {http.StatusOK, "application/json",
			`{"id":"resp_1","status":"failed","error":{"code":"invalid_encrypted_content","message":"` + said + `"},"output":[]}`},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			opts := []llms.CallOption{llms.WithTools([]llms.Tool{astraTool()})}
			if answer.contentType == "text/event-stream" {
				opts = append(opts, llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))
			}
			llm := newUnitLLM(t, WithBaseURL(azureV1), WithModel("gpt-6.1-terra"), WithHTTPClient(answer))
			_, err := llm.GenerateContent(t.Context(), history, opts...)
			var rejected *llms.ErrHistoryRejected
			require.ErrorAs(t, err, &rejected)
			require.Equal(t, llms.HistorySignatureInvalid, rejected.Fault)
			require.ErrorContains(t, err, said)
		})
	}
}
