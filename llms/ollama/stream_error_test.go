package ollama

import (
	"bufio"
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

var errUserStop = errors.New("user pressed stop")

func streamFrom(t *testing.T, ctx context.Context, write func(http.ResponseWriter, *http.Request), onChunk func()) (*llms.ContentResponse, error) {
	t.Helper()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "application/x-ndjson")
		write(w, r)
	}))
	t.Cleanup(srv.Close)

	llm, err := New(WithServerURL(srv.URL), WithModel("llama3"))
	require.NoError(t, err)

	return llm.GenerateContent(ctx,
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "how many rooms are free?")},
		llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error {
			onChunk()
			return nil
		}))
}

func TestAnErrorOllamaSendsInsideTheStreamIsAStreamFailure(t *testing.T) {
	t.Parallel()

	resp, err := streamFrom(t, t.Context(), func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, cutFrame("sixty rooms are")+"\n"+
			`{"error":"model runner has unexpectedly stopped"}`+"\n")
	}, func() {})

	require.ErrorIs(t, err, llms.ErrStreamFailed)
	assert.Contains(t, err.Error(), "model runner has unexpectedly stopped")
	require.NotNil(t, resp)
	assert.Equal(t, "sixty rooms are", resp.Choices[0].Content)
}

func TestAnOllamaStreamCutInsideAFrameIsIncomplete(t *testing.T) {
	t.Parallel()

	resp, err := streamFrom(t, t.Context(), func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, cutFrame("sixty rooms are")+"\n"+
			`{"model":"llama3","message":{"role":"assistant","content":" fr`)
	}, func() {})

	require.ErrorIs(t, err, llms.ErrIncompleteStream)
	require.NotErrorIs(t, err, llms.ErrStreamFailed)
	require.NotNil(t, resp)
	assert.Equal(t, "sixty rooms are", resp.Choices[0].Content)
	assert.True(t, tellsLostUsage(resp))
}

func tellsLostUsage(resp *llms.ContentResponse) bool {
	return slices.ContainsFunc(resp.Warnings, func(w llms.Warning) bool { return w.Option == "usage" })
}

func TestTheUsageIsLostOnlyWithTheFrameThatCarriesIt(t *testing.T) {
	t.Parallel()

	final := `{"model":"llama3","message":{"role":"assistant","content":" free"},"done":true,"done_reason":"stop","prompt_eval_count":7,"eval_count":3}`
	for name, tc := range map[string]struct {
		lines    string
		failOn   int
		wantLost bool
	}{
		"a server that closes without its final frame": {lines: cutFrame("sixty") + "\n", wantLost: true},
		"a listener that fails on the final frame":     {lines: cutFrame("sixty") + "\n" + final + "\n", failOn: 2},
		"an answer that came whole":                    {lines: cutFrame("sixty") + "\n" + final + "\n"},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			rt := showRoundTripper(func(*http.Request) (*http.Response, error) {
				return showHTTPResponse(http.StatusOK, "application/x-ndjson", tc.lines), nil
			})
			llm, err := New(WithServerURL("http://ollama.test"), WithModel("llama3"), WithHTTPClient(&http.Client{Transport: rt}))
			require.NoError(t, err)
			heard := 0
			resp, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
				llms.WithStreamingFunc(func(_ context.Context, chunk streaming.Chunk) error {
					if chunk.Type == streaming.ChunkTypeText {
						heard++
					}
					if heard == tc.failOn && tc.failOn > 0 {
						return errUserStop
					}
					return nil
				}))

			if tc.failOn > 0 {
				require.ErrorIs(t, err, errUserStop)
			} else {
				require.NoError(t, err)
			}
			require.NotNil(t, resp)
			assert.Equal(t, tc.wantLost, tellsLostUsage(resp))
		})
	}
}

func TestAnOllamaStreamCutWithACauseCarriesBothTheCauseAndTheContextError(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancelCause(t.Context())
	_, err := streamFrom(t, ctx, func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, cutFrame("sixty rooms are")+"\n")
		w.(http.Flusher).Flush()
		<-r.Context().Done()
	}, func() { cancel(errUserStop) })

	require.ErrorIs(t, err, llms.ErrIncompleteStream)
	require.ErrorIs(t, err, context.Canceled)
	require.ErrorIs(t, err, errUserStop)
}

func TestADroppedConnectionAfterTheFinalFrameLeavesTheOllamaAnswerComplete(t *testing.T) {
	t.Parallel()

	resp, err := streamFrom(t, t.Context(), func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, cutFrame("sixty rooms are free")+"\n"+
			`{"model":"llama3","message":{"role":"assistant","content":""},"done":true,"done_reason":"stop"}`+"\n")
		w.(http.Flusher).Flush()
		if conn, _, err := w.(http.Hijacker).Hijack(); err == nil {
			_ = conn.Close()
		}
	}, func() {})

	require.NoError(t, err)
	assert.Equal(t, "sixty rooms are free", resp.Choices[0].Content)
}

func TestADeadlineBeforeTheFirstFrameIsNotReportedAsACutStream(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer cancel()
	_, err := streamFrom(t, ctx, func(w http.ResponseWriter, r *http.Request) {
		w.(http.Flusher).Flush()
		<-r.Context().Done()
	}, func() {})

	require.ErrorIs(t, err, context.DeadlineExceeded)
	require.NotErrorIs(t, err, llms.ErrIncompleteStream)
}

func TestAnOllamaStreamCutInsideItsFirstFrameKeepsTheDeadline(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithTimeout(t.Context(), 200*time.Millisecond)
	defer cancel()
	_, err := streamFrom(t, ctx, func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, `{"model":"llama3","message":{"role":"assistant","content":"six`)
		w.(http.Flusher).Flush()
		<-r.Context().Done()
	}, func() {})

	require.ErrorIs(t, err, llms.ErrIncompleteStream)
	require.ErrorIs(t, err, context.DeadlineExceeded)
}

func TestAnHTTP2ResetIsAReadFailureNotAServerError(t *testing.T) {
	t.Parallel()

	final := `{"model":"llama3","message":{"role":"assistant","content":""},"done":true,"done_reason":"stop"}`
	for name, tc := range map[string]struct {
		lines        string
		wantComplete bool
	}{
		"after the final frame": {lines: cutFrame("sixty rooms are free") + "\n" + final + "\n", wantComplete: true},
		"inside the stream":     {lines: cutFrame("sixty rooms are free") + "\n"},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				w.Header().Set("Content-Type", "application/x-ndjson")
				_, _ = io.WriteString(w, tc.lines)
				w.(http.Flusher).Flush()
				panic(http.ErrAbortHandler)
			}))
			srv.EnableHTTP2 = true
			srv.StartTLS()
			t.Cleanup(srv.Close)

			llm, err := New(WithServerURL(srv.URL), WithModel("llama3"), WithHTTPClient(srv.Client()))
			require.NoError(t, err)

			resp, err := llm.GenerateContent(t.Context(),
				[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "how many rooms are free?")},
				llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))

			require.NotErrorIs(t, err, llms.ErrStreamFailed)
			if tc.wantComplete {
				require.NoError(t, err)
			} else {
				require.ErrorIs(t, err, llms.ErrIncompleteStream)
			}
			require.NotNil(t, resp)
			assert.Equal(t, "sixty rooms are free", resp.Choices[0].Content)
		})
	}
}

type failingTailBody struct {
	reader io.Reader
	err    error
}

func (b *failingTailBody) Read(p []byte) (int, error) {
	n, err := b.reader.Read(p)
	if errors.Is(err, io.EOF) {
		return n, b.err
	}
	return n, err
}

func (b *failingTailBody) Close() error {
	return nil
}

func TestABodyCloseErrorAfterTheFinalFrameLeavesTheOllamaAnswerComplete(t *testing.T) {
	t.Parallel()

	final := cutFrame("sixty rooms are free") + "\n" +
		`{"model":"llama3","message":{"role":"assistant","content":""},"done":true,"done_reason":"stop"}` + "\n"
	for name, tailErr := range map[string]error{
		"read on closed body":        http.ErrBodyReadAfterClose,
		"http2 response body closed": errors.New("http2: response body closed"),
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			rt := showRoundTripper(func(*http.Request) (*http.Response, error) {
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": {"application/x-ndjson"}},
					Body:       &failingTailBody{reader: strings.NewReader(final), err: tailErr},
				}, nil
			})
			llm, err := New(WithServerURL("http://ollama.test"), WithModel("llama3"),
				WithHTTPClient(&http.Client{Transport: rt}))
			require.NoError(t, err)

			resp, err := llm.GenerateContent(t.Context(),
				[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "how many rooms are free?")},
				llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))

			require.NoError(t, err)
			require.NotNil(t, resp)
			assert.Equal(t, "sixty rooms are free", resp.Choices[0].Content)
		})
	}
}

func TestALostHTTP2ConnectionIsACutStream(t *testing.T) {
	t.Parallel()

	rt := showRoundTripper(func(*http.Request) (*http.Response, error) {
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": {"application/x-ndjson"}},
			Body:       &failingTailBody{reader: strings.NewReader(cutFrame("sixty") + "\n"), err: errors.New("http2: client connection lost")},
		}, nil
	})
	llm, err := New(WithServerURL("http://ollama.test"), WithModel("llama3"), WithHTTPClient(&http.Client{Transport: rt}))
	require.NoError(t, err)

	_, err = llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
		llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))

	require.ErrorIs(t, err, llms.ErrIncompleteStream)
	require.NotErrorIs(t, err, llms.ErrStreamFailed)
}

func TestAFailedOllamaCallKeepsTheSecretsOfItsAddress(t *testing.T) {
	t.Parallel()

	gone := httptest.NewServer(http.NotFoundHandler())
	gone.Close()
	address := strings.Replace(gone.URL, "http://", "http://user:pass-secret@", 1) + "/ollama?token=query-secret"
	llm, err := New(WithServerURL(address), WithModel("llama3"))
	require.NoError(t, err)

	_, err = llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")})
	require.ErrorContains(t, err, strings.TrimPrefix(gone.URL, "http://"))
	assert.NotContains(t, err.Error(), "secret")
	_, err = llm.CreateEmbedding(t.Context(), []string{"hi"})
	require.ErrorContains(t, err, strings.TrimPrefix(gone.URL, "http://"))
	assert.NotContains(t, err.Error(), "secret")

	_, err = New(WithServerURL("http://user:s3cret%Pass@host"))
	require.Error(t, err)
	assert.NotContains(t, err.Error(), "s3cret")
}

func TestAnOversizedOllamaFrameIsAReadFailureNotAServerError(t *testing.T) {
	t.Parallel()

	oversized := cutFrame("sixty rooms are") + "\n" +
		`{"model":"llama3","message":{"role":"assistant","content":"` + strings.Repeat("a", 8_000_000) + `"}}` + "\n"
	rt := showRoundTripper(func(*http.Request) (*http.Response, error) {
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": {"application/x-ndjson"}},
			Body:       io.NopCloser(strings.NewReader(oversized)),
		}, nil
	})
	llm, err := New(WithServerURL("http://ollama.test"), WithModel("llama3"),
		WithHTTPClient(&http.Client{Transport: rt}))
	require.NoError(t, err)

	resp, err := llm.GenerateContent(t.Context(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "how many rooms are free?")},
		llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))

	require.ErrorIs(t, err, llms.ErrIncompleteStream)
	require.ErrorIs(t, err, bufio.ErrTooLong)
	require.NotErrorIs(t, err, llms.ErrStreamFailed)
	require.NotNil(t, resp)
	assert.Equal(t, "sixty rooms are", resp.Choices[0].Content)
}
