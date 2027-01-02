package anthropic_test

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/anthropic"
	"github.com/vxcontrol/langchaingo/llms/streaming"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const truncatedThenBroken = deliveredThenBroken + `event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{"output_tokens":4}}

event: error
data: {"type":"error","error":{"type":"overloaded_error","message":"overloaded"}}
`

func truncatedStreamThenError(t *testing.T, call ...llms.CallOption) (*llms.ContentResponse, error) {
	t.Helper()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, truncatedThenBroken)
	}))
	t.Cleanup(srv.Close)

	llm, err := anthropic.New(anthropic.WithToken("test-key"),
		anthropic.WithBaseURL(srv.URL), anthropic.WithModel("claude-haiku-4-5"))
	require.NoError(t, err)

	options := append([]llms.CallOption{
		llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }),
	}, call...)

	return llm.GenerateContent(context.Background(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "how many rooms are free?")},
		options...)
}

func TestAPartialAnswerStillAnswersTheTruncationQuestion(t *testing.T) {
	t.Parallel()

	resp, err := truncatedStreamThenError(t, llms.WithFailOnTruncation())

	require.Error(t, err)
	require.NotNil(t, resp, "the text already delivered must travel with the error")

	var apiErr *llms.Error
	require.True(t, errors.As(err, &apiErr), "the truncation error is reachable: %v", err)
	assert.Equal(t, llms.ErrCodeTruncated, apiErr.Code)
	assert.Contains(t, err.Error(), "overloaded", "the vendor error is kept alongside it")
}

func TestAPartialAnswerIsSilentWhenTruncationWasNotAsked(t *testing.T) {
	t.Parallel()

	_, err := truncatedStreamThenError(t)

	require.Error(t, err)
	var apiErr *llms.Error
	if errors.As(err, &apiErr) {
		assert.NotEqual(t, llms.ErrCodeTruncated, apiErr.Code)
	}
}

func TestAStreamedToolCallKeepsTheArgumentsThatCameWhenTheyDoNotEnd(t *testing.T) {
	t.Parallel()

	const (
		head = `data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-sonnet-5","content":[],"stop_reason":null,"usage":{"input_tokens":10,"output_tokens":1}}}

data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"write_file","input":{}}}

data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"path\": \"/work/"}}

`
		rest = `data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"scan.py\"}"}}

`
		blockStop = `data: {"type":"content_block_stop","index":0}

`
	)

	for name, tc := range map[string]struct {
		events, stopReason, arguments string
	}{
		"the limit cuts the JSON and the block never stops":   {head, "max_tokens", `{"path": "/work/`},
		"the limit cuts the JSON and the block stops":         {head + blockStop, "max_tokens", `{"path": "/work/`},
		"the JSON is whole and the block never stops":         {head + rest, "max_tokens", `{"path":"/work/scan.py"}`},
		"the model ends the turn on JSON that does not parse": {head + blockStop, "tool_use", `{"path": "/work/`},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			llm := answeringLLM(t, "text/event-stream", tc.events+
				`data: {"type":"message_delta","delta":{"stop_reason":"`+tc.stopReason+`"},"usage":{"output_tokens":700}}

data: {"type":"message_stop"}

`)
			resp, err := llm.GenerateContent(t.Context(),
				[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "save the scanner")},
				llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))
			require.NoError(t, err)

			call := llms.ToolCall{ID: "toolu_1", Type: "function", FunctionCall: &llms.FunctionCall{
				Name: "write_file", Arguments: tc.arguments,
			}}
			choice := resp.Choices[0]
			assert.Equal(t, []llms.ToolCall{call}, choice.ToolCalls)
			assert.Equal(t, []llms.ContentPart{call}, choice.Parts)
			assert.Equal(t, tc.stopReason, choice.StopReason)
			assert.Equal(t, tc.stopReason == "max_tokens", choice.Truncated)
			assert.Equal(t, 700, choice.GenerationInfo["CompletionTokens"])
		})
	}
}
