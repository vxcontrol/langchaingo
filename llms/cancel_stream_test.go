package llms_test

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/ollama"
	"github.com/vxcontrol/langchaingo/llms/openai"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

// sentTo answers for the vendor's own host, whose name decides which API the door takes.
type sentTo string

func (host sentTo) Do(req *http.Request) (*http.Response, error) {
	target, err := url.Parse(string(host))
	if err != nil {
		return nil, err
	}
	req.URL.Scheme, req.URL.Host = target.Scheme, target.Host
	return http.DefaultClient.Do(req) //nolint:gosec // the test's own server
}

func TestACancelledStreamStopsAtOnceAndIsNoAnswer(t *testing.T) {
	t.Parallel()

	const words = 300
	burst := func(word, end string) string { return strings.Repeat(word, words) + end }
	claude := func(kind, rest string) string {
		return fmt.Sprintf("event: %s\ndata: {\"type\":%q%s}\n\n", kind, kind, rest)
	}
	for name, tc := range map[string]struct {
		open func(t *testing.T, url string) llms.Model
		body string
	}{
		"openai, Chat Completions": {errorDoors["openai"].open, burst(
			`data: {"id":"1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"word "}}]}`+"\n\n",
			`data: {"id":"1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`+"\n\ndata: [DONE]\n\n")},
		"openai, Responses": {func(t *testing.T, url string) llms.Model {
			t.Helper()
			llm, err := openai.New(openai.WithToken("key"), openai.WithModel("gpt-6-luna"), openai.WithHTTPClient(sentTo(url)))
			require.NoError(t, err)
			return llm
		}, burst(
			`data: {"type":"response.output_text.delta","item_id":"m","delta":"word "}`+"\n\n",
			`data: {"type":"response.completed","response":{"id":"r","status":"completed","output":[]}}`+"\n\n")},
		"anthropic": {errorDoors["anthropic"].open, claude("message_start", `,"message":{"id":"1","role":"assistant","content":[],"usage":{"input_tokens":1,"output_tokens":1}}`) +
			claude("content_block_start", `,"index":0,"content_block":{"type":"text","text":""}`) +
			burst(claude("content_block_delta", `,"index":0,"delta":{"type":"text_delta","text":"word "}`),
				claude("content_block_stop", `,"index":0`)+claude("message_delta", `,"delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":300}`)+
					claude("message_stop", ""))},
		"googleai": {errorDoors["googleai"].open, burst(
			`data: {"candidates":[{"content":{"role":"model","parts":[{"text":"word "}]}}]}`+"\n\n",
			`data: {"candidates":[{"content":{"role":"model","parts":[{"text":"."}]},"finishReason":"STOP"}]}`+"\n\n")},
		"ollama": {func(t *testing.T, url string) llms.Model {
			t.Helper()
			llm, err := ollama.New(ollama.WithServerURL(url), ollama.WithModel("qwen3.5"))
			require.NoError(t, err)
			return llm
		}, burst(
			`{"model":"qwen3.5","message":{"role":"assistant","content":"word "},"done":false}`+"\n",
			`{"model":"qwen3.5","message":{"role":"assistant","content":""},"done":true,"done_reason":"stop"}`+"\n")},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if name == "ollama" && r.URL.Path != "/api/chat" {
					http.NotFound(w, r)
					return
				}
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprint(w, tc.body)
			}))
			defer server.Close()

			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			heard := 0
			resp, err := tc.open(t, server.URL).GenerateContent(ctx,
				[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "say it")},
				llms.WithTools([]llms.Tool{{Type: "function", Function: &llms.FunctionDefinition{Name: "terminal", Parameters: map[string]any{"type": "object"}}}}),
				llms.WithReasoning(llms.ReasoningMedium, 0),
				llms.WithStreamingFunc(func(_ context.Context, chunk streaming.Chunk) error {
					if chunk.Type == streaming.ChunkTypeText {
						if heard++; heard == 3 {
							cancel()
						}
					}
					return nil
				}))
			require.ErrorIs(t, err, context.Canceled)
			require.ErrorIs(t, err, llms.ErrIncompleteStream)
			assert.True(t, llms.IsCanceledError(err))
			assert.LessOrEqual(t, heard, 4, "words shown after the caller's stop")
			require.NotNil(t, resp)
			assert.True(t, strings.HasPrefix(resp.Choices[0].Content, "word word word"), "what arrived is returned")
			if name != "googleai" {
				assert.True(t, slices.ContainsFunc(resp.Warnings, func(w llms.Warning) bool { return w.Option == "usage" }),
					"token counts that never came look like a free call: %v", resp.Warnings)
			}
		})
	}
}
