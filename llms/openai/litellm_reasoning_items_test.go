package openai

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

const litellmReasoningItems = `[{"type":"reasoning","id":"rs_1","encrypted_content":"sealed-1"},` +
	`{"type":"reasoning","id":"rs_2","encrypted_content":"sealed-2","summary":[{"type":"summary_text","text":"both cities"}]}]`

func litellmGateway(t *testing.T) (string, *[]map[string]any) {
	t.Helper()

	var sent []map[string]any
	call := `{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		sent = append(sent, body)
		if body["stream"] == true {
			w.Header().Set("Content-Type", "text/event-stream")
			for _, event := range []string{
				`{"id":"1","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[` + call + `]}}]}`,
				`{"id":"1","choices":[{"index":0,"delta":{"reasoning_items":` + litellmReasoningItems + `}}]}`,
				`{"id":"1","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`, `[DONE]`,
			} {
				_, _ = io.WriteString(w, "data: "+event+"\n\n")
			}
			return
		}
		_, _ = io.WriteString(w, `{"id":"1","choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant","content":null,`+
			`"tool_calls":[`+call+`],"reasoning_items":`+litellmReasoningItems+`}}]}`)
	}))
	t.Cleanup(srv.Close)
	return srv.URL, &sent
}

func TestReasoningItemsOfALiteLLMGatewayGoBackWithTheToolLoop(t *testing.T) {
	t.Parallel()

	stream := llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil })
	for name, opts := range map[string][]llms.CallOption{"whole": nil, "streamed": {stream}} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			url, sent := litellmGateway(t)
			llm, err := New(WithBaseURL(url), WithToken("token"), WithModel("openai/gpt-5.6-terra"))
			require.NoError(t, err)
			opts = append(opts, llms.WithTools([]llms.Tool{{Type: "function", Function: &llms.FunctionDefinition{Name: "lookup"}}}))

			question := llms.TextParts(llms.ChatMessageTypeHuman, "compare them")
			answer, err := llm.GenerateContent(t.Context(), []llms.MessageContent{question}, opts...)
			require.NoError(t, err)
			require.Equal(t, "both cities", answer.Choices[0].Reasoning.Content)

			stored, err := json.Marshal(answer.Choices[0].Message())
			require.NoError(t, err)
			var turn llms.MessageContent
			require.NoError(t, json.Unmarshal(stored, &turn))
			history := []llms.MessageContent{question, turn, {Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{
				llms.ToolCallResponse{ToolCallID: "call_1", Name: "lookup", Content: "sunny"},
			}}}
			_, err = llm.GenerateContent(t.Context(), history, opts...)
			require.NoError(t, err)

			assistant := (*sent)[1]["messages"].([]any)[1].(map[string]any)
			assert.Equal(t, []any{
				map[string]any{"type": "reasoning", "id": "rs_1", "encrypted_content": "sealed-1", "summary": []any{}},
				map[string]any{"type": "reasoning", "id": "rs_2", "encrypted_content": "sealed-2",
					"summary": []any{map[string]any{"type": "summary_text", "text": "both cities"}}},
			}, assistant["reasoning_items"])

			for model, to := range map[string]string{"gpt-5.6-terra": url, "deepseek/deepseek-v4-pro": url} {
				other, err := New(WithBaseURL(to), WithToken("token"), WithModel(model))
				require.NoError(t, err)
				_, err = other.GenerateContent(t.Context(), history, opts...)
				require.NoError(t, err)
				last := (*sent)[len(*sent)-1]["messages"].([]any)[1].(map[string]any)
				assert.NotContains(t, last, "reasoning_items", model)
			}
		})
	}
}

func TestAGatewaysReasoningTextIsKeptBesideItsSealedItem(t *testing.T) {
	t.Parallel()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, `{"id":"1","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"ok",`+
			`"reasoning_content":"thought it over","reasoning_items":[{"type":"reasoning","id":"rs_1","encrypted_content":"sealed"}]}}]}`)
	}))
	t.Cleanup(srv.Close)
	llm, err := New(WithBaseURL(srv.URL), WithToken("token"), WithModel("openai/gpt-6-luna"))
	require.NoError(t, err)

	answer, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")})
	require.NoError(t, err)
	got := answer.Choices[0].Reasoning
	assert.Equal(t, "thought it over", got.Content)
	require.Len(t, got.Sequence(), 1)
	assert.Equal(t, []byte("sealed"), got.Sequence()[0].Redacted)
}
