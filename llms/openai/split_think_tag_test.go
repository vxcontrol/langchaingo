package openai

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

func TestAThinkTagCutBetweenChunksStillEndsTheThinking(t *testing.T) {
	t.Parallel()

	for name, chunks := range map[string][]string{
		"the closing tag":      {"<think>plan</thi", "nk>Paris"},
		"the opening tag":      {"<thi", "nk>plan</think>Paris"},
		"an end like a tag":    {"<think>plan</think>Par", "is"},
		"held until the end":   {"<think>plan</think>Paris", " <"},
		"one character a time": {"<", "t", "h", "i", "n", "k", ">", "plan", "<", "/", "think", ">", "Paris"},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				for i, chunk := range chunks {
					finish := "null"
					if i == len(chunks)-1 {
						finish = `"stop"`
					}
					content, _ := json.Marshal(chunk)
					fmt.Fprintf(w, "data: {\"id\":\"1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":%s},\"finish_reason\":%s}]}\n\n", content, finish)
				}
				fmt.Fprint(w, "data: [DONE]\n\n")
			}))
			t.Cleanup(srv.Close)

			llm, err := New(WithBaseURL(srv.URL), WithToken("token"), WithModel("my-local-model"))
			require.NoError(t, err)
			var shown, thought string
			resp, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "capital?")},
				llms.WithStreamingFunc(func(_ context.Context, chunk streaming.Chunk) error {
					shown += chunk.Content
					if chunk.Reasoning != nil {
						thought += chunk.Reasoning.Content
					}
					return nil
				}))
			require.NoError(t, err)

			want := "Paris"
			if name == "held until the end" {
				want = "Paris <"
			}
			assert.Equal(t, want, resp.Choices[0].Content)
			assert.Equal(t, "plan", resp.Choices[0].Reasoning.Content)
			assert.Equal(t, want, shown)
			assert.Equal(t, "plan", thought)
		})
	}
}
