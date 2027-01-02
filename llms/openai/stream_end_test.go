package openai

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

func TestACutStreamReturnsThePartialAnswerWithAnError(t *testing.T) {
	t.Parallel()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, `data: {"choices":[{"index":0,"delta":{"role":"assistant","content":"partial"}}]}`+"\n\n")
	}))
	t.Cleanup(srv.Close)

	llm, err := New(WithBaseURL(srv.URL), WithToken("token"), WithModel("gpt-4.1"))
	require.NoError(t, err)

	resp, err := llm.GenerateContent(t.Context(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
		llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))

	require.ErrorIs(t, err, llms.ErrIncompleteStream)
	require.NotNil(t, resp)
	require.Len(t, resp.Choices, 1)
	assert.Equal(t, "partial", resp.Choices[0].Content)
	require.Len(t, resp.Warnings, 1)
	assert.Equal(t, "usage", resp.Warnings[0].Option)
}

func TestImpossibleChatStreamIndexesFailWithThePartialAnswer(t *testing.T) {
	t.Parallel()

	for name, choice := range map[string]string{
		"a negative choice":    `{"index":-1,"delta":{"content":"wrong"}}`,
		"a negative tool call": `{"index":0,"delta":{"tool_calls":[{"index":-1,"id":"call_1","function":{"name":"lookup","arguments":"{}"}}]}}`,
		"a huge choice":        `{"index":9223372036854775807,"delta":{"content":"wrong"}}`,
		"a huge tool call":     `{"index":0,"delta":{"tool_calls":[{"index":9223372036854775807,"id":"call_1","function":{"name":"lookup","arguments":"{}"}}]}}`,
	} {
		t.Run(name, func(t *testing.T) {
			stream := `data: {"choices":[{"index":0,"delta":{"content":"partial"}}]}` + "\n\n" +
				`data: {"choices":[` + choice + "]}\n\ndata: [DONE]\n\n"
			llm := newUnitLLM(t, WithModel("gpt-4.1"), WithHTTPClient(cannedDoer(stream)))
			resp, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
				llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))
			require.ErrorIs(t, err, llms.ErrStreamFailed)
			require.ErrorContains(t, err, "index")
			require.NotNil(t, resp)
			require.Equal(t, "partial", resp.Choices[0].Content)
		})
	}
}

func TestANullToolCallInAStreamIsSkipped(t *testing.T) {
	t.Parallel()

	stream := `data: {"choices":[{"index":0,"delta":{"content":"ok","tool_calls":[null]}}]}` + "\n\n" +
		`data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}` + "\n\ndata: [DONE]\n\n"
	llm := newUnitLLM(t, WithModel("gpt-4.1"), WithHTTPClient(cannedDoer(stream)))
	resp, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
		llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))
	require.NoError(t, err)
	require.Equal(t, "ok", resp.Choices[0].Content)
	require.Empty(t, resp.Choices[0].ToolCalls)
}

func TestACutToolCallIsLeftOutOfThePartialAnswer(t *testing.T) {
	t.Parallel()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, `data: {"choices":[{"index":0,"delta":{"role":"assistant","content":"checking",`+
			`"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"weather",`+
			`"arguments":"{\"city\":\"Paris\"}"}},{"index":1,"id":"call_2","type":"function",`+
			`"function":{"name":"weather","arguments":"{\"city\":\"Ro"}}]}}]}`+"\n\n")
	}))
	t.Cleanup(srv.Close)

	llm, err := New(WithBaseURL(srv.URL), WithToken("token"), WithModel("gpt-4.1"))
	require.NoError(t, err)

	resp, err := llm.GenerateContent(t.Context(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "weather in Paris and Rome?")},
		llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))

	require.ErrorIs(t, err, llms.ErrIncompleteStream)
	require.NotNil(t, resp)
	assert.Equal(t, "checking", resp.Choices[0].Content)
	require.Len(t, resp.Choices[0].ToolCalls, 1)
	assert.JSONEq(t, `{"city":"Paris"}`, resp.Choices[0].ToolCalls[0].FunctionCall.Arguments)
}

func TestAStreamCutAfterEveryChoiceFinishedWarnsOnlyWhenItsUsageIsLost(t *testing.T) {
	t.Parallel()

	const (
		answer = `data: {"choices":[{"index":0,"delta":{"role":"assistant","content":"done"}}]}` + "\n\n" +
			`data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}` + "\n\n"
		usage = `data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}` + "\n\n"
		done  = "data: [DONE]\n\n"
	)
	for name, tc := range map[string]struct {
		stream     string
		lost       bool
		completion int
	}{
		"cut before the usage chunk": {stream: answer, lost: true},
		"cut after empty usages":     {stream: strings.ReplaceAll(answer, `]}`, `],"usage":{}}`), lost: true},
		"cut after a cost alone": {
			stream: strings.ReplaceAll(answer, `]}`, `],"usage":{"cost_details":{"upstream_inference_prompt_cost":0}}}`), lost: true,
		},
		"cut after the usage chunk":  {stream: answer + usage, completion: 3},
		"a full stream":              {stream: answer + usage + done, completion: 3},
		"a host that sends no usage": {stream: answer + done},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, tc.stream)
			}))
			t.Cleanup(srv.Close)

			llm, err := New(WithBaseURL(srv.URL), WithToken("token"), WithModel("gpt-4.1"))
			require.NoError(t, err)

			resp, err := llm.GenerateContent(t.Context(),
				[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
				llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))

			require.NoError(t, err)
			require.Len(t, resp.Choices, 1)
			assert.Equal(t, "done", resp.Choices[0].Content)
			assert.Equal(t, tc.completion, resp.Choices[0].GenerationInfo["CompletionTokens"])
			lost := slices.ContainsFunc(resp.Warnings, func(w llms.Warning) bool {
				return w.Kind == llms.WarningDrop && w.Option == "usage"
			})
			assert.Equal(t, tc.lost, lost, "warnings: %v", resp.Warnings)
		})
	}
}
