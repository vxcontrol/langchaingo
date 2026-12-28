package bedrock_test

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/aws/aws-sdk-go-v2/aws/protocol/eventstream"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/bedrock"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

func converseAnswerToSchema(
	t *testing.T, model, stopReason string, streamed bool, texts ...string,
) (*llms.ContentResponse, error) {
	t.Helper()

	const usage = `{"inputTokens":7,"outputTokens":5,"totalTokens":12}`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		if !streamed {
			content := make([]map[string]string, len(texts))
			for i, text := range texts {
				content[i] = map[string]string{"text": text}
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"output":     map[string]any{"message": map[string]any{"role": "assistant", "content": content}},
				"stopReason": stopReason, "usage": json.RawMessage(usage),
			})
			return
		}
		w.Header().Set("Content-Type", "application/vnd.amazon.eventstream")
		enc := eventstream.NewEncoder()
		writeConverseEvent(t, w, enc, "messageStart", `{"role":"assistant"}`)
		for i, text := range texts {
			writeConverseEvent(t, w, enc, "contentBlockDelta", fmt.Sprintf(`{"contentBlockIndex":%d,"delta":{"text":%q}}`, i, text))
			writeConverseEvent(t, w, enc, "contentBlockStop", fmt.Sprintf(`{"contentBlockIndex":%d}`, i))
		}
		writeConverseEvent(t, w, enc, "messageStop", `{"stopReason":"`+stopReason+`"}`)
		writeConverseEvent(t, w, enc, "metadata", `{"usage":`+usage+`}`)
	}))
	t.Cleanup(srv.Close)

	options := []llms.CallOption{llms.WithStructuredOutput(llms.StructuredOutputConfig{Name: "s", Schema: json.RawMessage(warnSchema)})}
	if streamed {
		options = append(options, llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))
	}
	return bedrockLLMAgainst(t, srv, bedrock.WithModel(model), bedrock.WithConverseAPI()).
		GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, options...)
}

func TestAConverseAnswerThatNeverMatchedTheSchemaIsAnErrorWithItsUsage(t *testing.T) {
	t.Parallel()

	for _, stopReason := range []string{"malformed_model_output", "schema_enforcement_failed"} {
		for _, streamed := range []bool{false, true} {
			for _, texts := range [][]string{nil, {`{"answer":`}, {`{"answer":"ok"}`}} {
				resp, err := converseAnswerToSchema(t, "us.anthropic.claude-opus-5-6", stopReason, streamed, texts...)

				var missed *llms.ErrStructuredOutputValidation
				require.ErrorAs(t, err, &missed, "%s streamed=%t %v", stopReason, streamed, texts)
				require.Equal(t, stopReason, missed.StopReason)
				require.Equal(t, 5, resp.Choices[0].GenerationInfo["CompletionTokens"], "the vendor bills the answer")
			}
		}
	}
}

func TestTheConverseSchemaAnswerIsTheLastTextOnClaudeAfter55(t *testing.T) {
	t.Parallel()

	for _, streamed := range []bool{false, true} {
		for _, model := range []string{
			"us.anthropic.claude-opus-5-6",
			"arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-sonnet-5-6",
		} {
			resp, err := converseAnswerToSchema(t, model, "end_turn", streamed, `{"answer":"unfin`, `{"answer":"ok"}`)
			require.NoError(t, err, "%s streamed=%t", model, streamed)
			require.JSONEq(t, `{"answer":"ok"}`, resp.Choices[0].Content, model)
			require.Len(t, resp.Choices[0].Parts, 2, model)
		}

		resp, err := converseAnswerToSchema(t, "us.anthropic.claude-opus-5-5", "end_turn", streamed, `{"answer":`, `"ok"}`)
		require.NoError(t, err)
		require.JSONEq(t, `{"answer":"ok"}`, resp.Choices[0].Content, "one answer over two blocks")
	}
}
