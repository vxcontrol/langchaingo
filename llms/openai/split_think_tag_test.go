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

func TestAnAnswerThatQuotesATagKeepsItsEnd(t *testing.T) {
	t.Parallel()

	for name, tc := range map[string]struct {
		deltas        []string
		text, thought string
	}{
		"cut between chunks": {
			deltas: []string{
				`{"content":"Wrap the plan in "}`, `{"content":"<"}`, `{"content":"think"}`, `{"content":">"}`,
				`{"content":" and never close it. Then run nmap."}`,
			},
			text: "Wrap the plan in <think> and never close it. Then run nmap.",
		},
		"inside a JSON string": {
			deltas: []string{`{"content":"{\"note\":\"the app leaks "}`, `{"content":"<think> blocks\"}"}`},
			text:   `{"note":"the app leaks <think> blocks"}`,
		},
		"after the model's own thinking": {
			deltas: []string{`{"content":"<think>plan</think>Use "}`, `{"content":"<thinking> here, not </thi"}`},
			text:   "Use <thinking> here, not </thi", thought: "plan",
		},
		"but not one that opens the answer": {
			deltas: []string{`{"content":"\n<think>plan "}`, `{"content":"goes on"}`},
			text:   "\n", thought: "plan goes on",
		},
		"after reasoning in a field of its own": {
			deltas: []string{`{"reasoning_content":"plan"}`, `{"content":"Write <think> and </think>"}`, `{"content":" around it"}`},
			text:   "Write <think> and </think> around it", thought: "plan",
		},
		"in an answer that began beside reasoning in a field of its own": {
			deltas: []string{`{"reasoning_content":"plan","content":"Write"}`, `{"content":" <think> and </think> around it"}`},
			text:   "Write <think> and </think> around it", thought: "plan",
		},
		"before reasoning in a field of its own": {
			deltas: []string{`{"content":"Say <think> to"}`, `{"reasoning":"plan","content":" reason"}`, `{"content":" aloud"}`},
			text:   "Say <think> to reason aloud", thought: "plan",
		},
		"but not one that opens the answer after reasoning in a field of its own": {
			deltas: []string{`{"reasoning_content":"plan"}`, `{"content":"<think>\n\n"}`, `{"content":"</think>\n\nUse <think>"}`, `{"content":" here"}`},
			text:   "\n\nUse <think> here", thought: "plan\n\n",
		},
		"nor one that reasoning in a field of its own came after": {
			deltas: []string{`{"content":"<think>"}`, `{"reasoning_content":"plan"}`, `{"content":"</think>Paris"}`},
			text:   "Paris", thought: "plan",
		},
		"or only seems to, before reasoning in a field of its own": {
			deltas: []string{`{"content":"a <"}`, `{"reasoning":"plan","content":" b"}`},
			text:   "a < b", thought: "plan",
		},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			var heard heardStream
			resp, err := answerTo(t, streamOf(tc.deltas...), llms.WithStreamingFunc(heard.hear))

			require.NoError(t, err)
			assert.Equal(t, tc.text, resp.Choices[0].Content)
			assert.Equal(t, tc.text, heard.text)
			var thought string
			if resp.Choices[0].Reasoning != nil {
				thought = resp.Choices[0].Reasoning.Content
			}
			assert.Equal(t, tc.thought, thought)
		})
	}
}

func TestAnAnswerCutInsideItsThinkingReadsTheSameWholeAndStreamed(t *testing.T) {
	t.Parallel()

	whole, err := answerTo(t, `{"choices":[{"index":0,"finish_reason":"length","message":{"role":"assistant","content":"<think>First I look"}}]}`)
	require.NoError(t, err)
	streamed, err := answerTo(t, `data: {"choices":[{"index":0,"delta":{"content":"<think>First I look"}}]}`+"\n\n"+
		`data: {"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}`+"\n\ndata: [DONE]\n\n", llms.WithStreamingFunc(new(heardStream).hear))
	require.NoError(t, err)

	for _, resp := range []*llms.ContentResponse{whole, streamed} {
		assert.Empty(t, resp.Choices[0].Content)
		require.NotNil(t, resp.Choices[0].Reasoning)
		assert.Equal(t, "First I look", resp.Choices[0].Reasoning.Content)
		assert.True(t, resp.Choices[0].Truncated)
	}
}

func TestAnAnswerThatEndsWithoutClosingItsTagIsStillTheAnswer(t *testing.T) {
	t.Parallel()

	resp, err := answerTo(t, `{"choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"<think>port 22 is open. The answer: 22"}}]}`)
	require.NoError(t, err)
	assert.Equal(t, "<think>port 22 is open. The answer: 22", resp.Choices[0].Content)
}
