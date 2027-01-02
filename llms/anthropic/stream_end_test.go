package anthropic_test

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/anthropic"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

const overloadedEvent = `event: error
data: {"type":"error","error":{"type":"overloaded_error","message":"overloaded"}}
`

func TestAnAnthropicStreamWithoutMessageStopIsAnError(t *testing.T) {
	t.Parallel()

	resp, err := streamThenFail(t, "")

	require.ErrorIs(t, err, llms.ErrIncompleteStream)
	require.NotNil(t, resp)
	require.NotEmpty(t, resp.Choices)
	assert.Equal(t, "sixty rooms are free", resp.Choices[0].Content)
}

func TestAnAnthropicErrorEventIsAStreamFailure(t *testing.T) {
	t.Parallel()

	_, err := streamThenFail(t, overloadedEvent)

	require.ErrorIs(t, err, llms.ErrStreamFailed)
}

func TestImpossibleContentBlockIndexesFailWithThePartialAnswer(t *testing.T) {
	t.Parallel()

	for name, event := range map[string]string{
		"start":     `{"type":"content_block_start","index":%s,"content_block":{"type":"text","text":""}}`,
		"text":      `{"type":"content_block_delta","index":%s,"delta":{"type":"text_delta","text":"wrong"}}`,
		"tool":      `{"type":"content_block_delta","index":%s,"delta":{"type":"input_json_delta","partial_json":"{}"}}`,
		"thinking":  `{"type":"content_block_delta","index":%s,"delta":{"type":"thinking_delta","thinking":"wrong"}}`,
		"signature": `{"type":"content_block_delta","index":%s,"delta":{"type":"signature_delta","signature":"wrong"}}`,
		"stop":      `{"type":"content_block_stop","index":%s}`,
	} {
		for _, index := range []string{"-1", "1e19"} {
			t.Run(name+" "+index, func(t *testing.T) {
				doer := &messageDoer{answer: deliveredThenBroken + "data: " + fmt.Sprintf(event, index) + "\n\n" + finishedTail}
				llm, err := anthropic.New(anthropic.WithToken("token"), anthropic.WithHTTPClient(doer))
				require.NoError(t, err)
				resp, err := ask(t, llm, "claude-haiku-4-5",
					llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))
				require.ErrorIs(t, err, llms.ErrStreamFailed)
				require.ErrorContains(t, err, "index")
				require.NotNil(t, resp)
				require.Equal(t, "sixty rooms are free", resp.Choices[0].Content)
			})
		}
	}
}

func TestTheDoneChunkArrivesBeforeGenerateContentReturns(t *testing.T) {
	t.Parallel()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, deliveredThenBroken+overloadedEvent)
	}))
	t.Cleanup(srv.Close)

	llm, err := anthropic.New(anthropic.WithToken("test-key"),
		anthropic.WithBaseURL(srv.URL), anthropic.WithModel("claude-haiku-4-5"))
	require.NoError(t, err)

	var done atomic.Bool
	_, err = llm.GenerateContent(context.Background(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "how many rooms are free?")},
		llms.WithStreamingFunc(func(_ context.Context, chunk streaming.Chunk) error {
			if chunk.Type == streaming.ChunkTypeDone {
				time.Sleep(50 * time.Millisecond)
				done.Store(true)
			}
			return nil
		}))

	require.Error(t, err)
	assert.True(t, done.Load(), "the stream's done chunk must reach the caller before GenerateContent returns")
}

const finishedTail = `event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":5}}

event: message_stop
data: {"type":"message_stop"}

`

var errUserStop = errors.New("user pressed stop")

func streamThenDrop(t *testing.T, ctx context.Context, tail string, onChunk func()) (*llms.ContentResponse, error) {
	t.Helper()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, deliveredThenBroken+tail)
		w.(http.Flusher).Flush()
		if tail == "" {
			<-r.Context().Done()
			return
		}
		conn, _, err := w.(http.Hijacker).Hijack()
		if err == nil {
			_ = conn.Close()
		}
	}))
	t.Cleanup(srv.Close)

	llm, err := anthropic.New(anthropic.WithToken("test-key"),
		anthropic.WithBaseURL(srv.URL), anthropic.WithModel("claude-haiku-4-5"))
	require.NoError(t, err)

	return llm.GenerateContent(ctx,
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "how many rooms are free?")},
		llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error {
			onChunk()
			return nil
		}))
}

func TestADroppedConnectionAfterTheStopReasonLeavesTheAnswerComplete(t *testing.T) {
	t.Parallel()

	stopReason, _, _ := strings.Cut(finishedTail, "event: message_stop")
	for _, tail := range []string{finishedTail, stopReason} {
		resp, err := streamThenDrop(t, t.Context(), tail, func() {})

		require.NoError(t, err, tail)
		assert.Equal(t, "sixty rooms are free", resp.Choices[0].Content)
		assert.Equal(t, "end_turn", resp.Choices[0].StopReason)
		assert.Equal(t, 5, resp.Choices[0].GenerationInfo["OutputTokens"])
	}
}

func TestABlockOfAnUnknownKindDoesNotCostTheAnswer(t *testing.T) {
	t.Parallel()

	const note = `{"type":"server_note","note":"x"}`
	whole := `{"id":"m","type":"message","role":"assistant","content":[` + note + `,{"note":"y"},{"type":"text","text":"sixty rooms"}],` +
		`"stop_reason":"end_turn","usage":{"input_tokens":1000,"output_tokens":800}}`
	streamed := "data: " + strings.Join([]string{
		`{"type":"message_start","message":{"id":"m","type":"message","role":"assistant","content":[],"usage":{"input_tokens":1000}}}`,
		`{"type":"content_block_start","index":0,"content_block":` + note + `}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"a note's own text"}}`,
		`{"type":"content_block_stop","index":0}`,
		`{"type":"content_block_start","index":1,"content_block":{"note":"y"}}`,
		`{"type":"content_block_stop","index":1}`,
		`{"type":"content_block_start","index":2,"content_block":{"type":"text","text":""}}`,
		`{"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"sixty "}}`,
		`{"type":"content_block_delta","index":2,"delta":{"type":"note_delta","note":"x"}}`,
		`{"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"rooms"}}`,
		`{"type":"content_block_stop","index":2}`,
		`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":800}}`,
		`{"type":"message_stop"}`,
	}, "\n\ndata: ") + "\n\n"

	for answer, opts := range map[string][]llms.CallOption{
		whole: nil, streamed: {llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil })},
	} {
		llm, err := anthropic.New(anthropic.WithToken("k"), anthropic.WithHTTPClient(&messageDoer{answer: answer}), anthropic.WithModel("claude-sonnet-5"))
		require.NoError(t, err)
		resp, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "how many?")}, opts...)
		require.NoError(t, err)
		assert.Equal(t, "sixty rooms", resp.Choices[0].Content)
		assert.Equal(t, 800, resp.Choices[0].GenerationInfo["OutputTokens"])
	}
}

func TestAnAnswerOfUnknownBlocksAloneIsNoEmptyOne(t *testing.T) {
	t.Parallel()

	for answer, want := range map[string]string{
		`{"type":"server_note","note":"sixty rooms"}`: "nothing but server_note",
		`{"text":"sixty rooms"}`:                      "nothing but a block without a type",
	} {
		llm, err := anthropic.New(anthropic.WithToken("k"), anthropic.WithModel("claude-sonnet-5"), anthropic.WithHTTPClient(&messageDoer{
			answer: `{"id":"m","type":"message","role":"assistant","content":[` + answer + `],"stop_reason":"end_turn","usage":{"output_tokens":800}}`,
		}))
		require.NoError(t, err)
		resp, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "how many?")})
		require.ErrorContains(t, err, want)
		assert.Equal(t, 800, resp.Choices[0].GenerationInfo["OutputTokens"], "what it cost is told beside the error")
	}
}

func TestARefusalBesideUnknownBlocksIsARefusal(t *testing.T) {
	t.Parallel()

	llm, err := anthropic.New(anthropic.WithToken("k"), anthropic.WithModel("claude-sonnet-5"), anthropic.WithHTTPClient(&messageDoer{
		answer: `{"id":"m","type":"message","role":"assistant","content":[{"type":"server_note"}],"stop_reason":"refusal","usage":{"output_tokens":800}}`,
	}))
	require.NoError(t, err)
	_, err = llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "how many?")})

	var refusal *anthropic.ErrModelRefusal
	require.ErrorAs(t, err, &refusal)
	assert.Equal(t, 800, refusal.OutputTokens)
}

func TestAStreamCutInsideAnEventIsIncomplete(t *testing.T) {
	t.Parallel()

	resp, err := streamThenDrop(t, t.Context(), "event: content_block_delta\n"+
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" and mo`, func() {})

	require.ErrorIs(t, err, llms.ErrIncompleteStream)
	require.NotNil(t, resp)
	assert.Equal(t, "sixty rooms are free", resp.Choices[0].Content)
}

func TestAStreamCutWithACauseCarriesBothTheCauseAndTheContextError(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancelCause(t.Context())
	_, err := streamThenDrop(t, ctx, "", func() { cancel(errUserStop) })

	require.ErrorIs(t, err, llms.ErrIncompleteStream)
	require.ErrorIs(t, err, context.Canceled)
	require.ErrorIs(t, err, errUserStop)
}
