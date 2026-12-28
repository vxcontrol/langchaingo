package googleai

import (
	"encoding/json"
	"net/http"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
)

func TestResultsOfParallelCallsGoToGeminiInOneContent(t *testing.T) {
	t.Parallel()

	call := func(ids ...string) llms.MessageContent {
		turn := llms.MessageContent{Role: llms.ChatMessageTypeAI}
		for _, id := range ids {
			turn.Parts = append(turn.Parts, llms.ToolCall{
				ID: id, Type: "function", FunctionCall: &llms.FunctionCall{Name: "lookup_" + id, Arguments: `{}`},
			})
		}
		return turn
	}
	result := func(id string) llms.MessageContent {
		return llms.MessageContent{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{
			llms.ToolCallResponse{ToolCallID: id, Name: "lookup_" + id, Content: "found"},
		}}
	}
	history := []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "Look both up."),
		call("a", "b"), result("a"), result("b"),
		call("c"), {Role: llms.ChatMessageTypeTool}, result("c"),
		llms.TextParts(llms.ChatMessageTypeHuman, "Go on."),
	}

	client := func(rt *captureTransport) []Option {
		return []Option{WithAPIKey("unit-test-key"), WithDefaultModel("gemini-3.8-flash"), WithHTTPClient(&http.Client{Transport: rt})}
	}
	for name, send := range map[string]func(*captureTransport) error{
		"a call": func(rt *captureTransport) error {
			llm, err := New(t.Context(), client(rt)...)
			require.NoError(t, err)
			_, err = llm.GenerateContent(t.Context(), history)
			return err
		},
		"a cache": func(rt *captureTransport) error {
			helper, err := NewCachingHelper(t.Context(), client(rt)...)
			require.NoError(t, err)
			_, err = helper.CreateCachedContent(t.Context(), "gemini-3.8-flash", history, time.Hour, "")
			return err
		},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			rt := &captureTransport{resp: `{"candidates":[{"content":{"role":"model","parts":[{"text":"done"}]},"finishReason":"STOP"}]}`}
			require.NoError(t, send(rt))

			assert.Equal(t, []string{
				"user",
				"model calls lookup_a calls lookup_b",
				"user answers lookup_a answers lookup_b",
				"model calls lookup_c",
				"user answers lookup_c",
				"user",
			}, turnsOf(t, rt.body))
		})
	}
}

func turnsOf(t *testing.T, body []byte) []string {
	t.Helper()

	var sent struct {
		Contents []struct {
			Role  string `json:"role"`
			Parts []struct {
				FunctionCall, FunctionResponse *struct{ Name string }
			} `json:"parts"`
		} `json:"contents"`
	}
	require.NoError(t, json.Unmarshal(body, &sent))
	turns := make([]string, 0, len(sent.Contents))
	for _, content := range sent.Contents {
		turn := content.Role
		for _, part := range content.Parts {
			if part.FunctionCall != nil {
				turn += " calls " + part.FunctionCall.Name
			}
			if part.FunctionResponse != nil {
				turn += " answers " + part.FunctionResponse.Name
			}
		}
		turns = append(turns, turn)
	}
	return turns
}
