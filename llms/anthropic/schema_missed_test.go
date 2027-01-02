package anthropic_test

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/anthropic"
)

func answerToSchema(t *testing.T, model, stopReason string, texts ...string) (*llms.ContentResponse, error) {
	t.Helper()

	content := make([]map[string]any, len(texts))
	for i, text := range texts {
		content[i] = map[string]any{"type": "text", "text": text}
	}
	reply, err := json.Marshal(map[string]any{
		"id": "msg", "type": "message", "role": "assistant", "model": model, "content": content,
		"stop_reason": stopReason, "usage": map[string]any{"input_tokens": 7, "output_tokens": 5},
	})
	require.NoError(t, err)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(reply)
	}))
	t.Cleanup(srv.Close)

	llm, err := anthropic.New(anthropic.WithToken("k"), anthropic.WithBaseURL(srv.URL), anthropic.WithModel(model))
	require.NoError(t, err)
	return llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
		llms.WithStructuredOutput(llms.StructuredOutputConfig{Name: "s", Schema: json.RawMessage(
			`{"type":"object","additionalProperties":false,"required":["answer"],"properties":{"answer":{"type":"string"}}}`)}))
}

func TestAnAnswerThatNeverMatchedTheSchemaIsAnErrorWithItsUsage(t *testing.T) {
	t.Parallel()

	for _, texts := range [][]string{nil, {`{"answer":`}, {`{"answer":"ok"}`}} {
		resp, err := answerToSchema(t, "claude-opus-5-6", "schema_enforcement_failed", texts...)

		var missed *llms.ErrStructuredOutputValidation
		require.ErrorAs(t, err, &missed, "%v", texts)
		require.Equal(t, "schema_enforcement_failed", missed.StopReason)
		require.Equal(t, 5, resp.Choices[0].GenerationInfo["CompletionTokens"], "the vendor bills the answer")
	}
}

func TestTheSchemaAnswerIsTheLastTextOnClaudeAfter55(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"claude-opus-5-6", "claude-sonnet-5-6"} {
		resp, err := answerToSchema(t, model, "end_turn", `{"answer":"unfin`, `{"answer":"ok"}`)
		require.NoError(t, err, model)
		require.JSONEq(t, `{"answer":"ok"}`, resp.Choices[0].Content, model)
	}

	resp, err := answerToSchema(t, "claude-opus-5-5", "end_turn", `{"answer":`, `"ok"}`)
	require.NoError(t, err)
	require.JSONEq(t, `{"answer":"ok"}`, resp.Choices[0].Content, "one answer over two blocks")
}
