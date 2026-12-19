package ollama

import (
	"encoding/json"
	"io"
	"net/http"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
)

func TestAnUnknownEffortIsRefusedBeforeTheRequestIsSent(t *testing.T) {
	t.Parallel()

	var calls atomic.Int32
	rt := showRoundTripper(func(req *http.Request) (*http.Response, error) {
		calls.Add(1)
		_, _ = io.Copy(io.Discard, req.Body)
		if req.URL.Path == "/api/show" {
			return showHTTPResponse(http.StatusOK, "application/json",
				`{"capabilities":["completion","thinking"],"thinking":{"values":[false,"low","high"],"default":"high"}}`), nil
		}
		return showHTTPResponse(http.StatusOK, "application/x-ndjson",
			`{"model":"m","message":{"role":"assistant","content":"ok"},"done":true,"done_reason":"stop"}`+"\n"), nil
	})
	llm, err := New(WithServerURL("http://ollama.test"), WithModel("m"),
		WithHTTPClient(&http.Client{Transport: rt}))
	require.NoError(t, err)

	_, err = llm.GenerateContent(t.Context(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
		llms.WithReasoning("banana", 0))

	var apiErr *llms.Error
	require.ErrorAs(t, err, &apiErr)
	assert.Equal(t, llms.ErrCodeInvalidRequest, apiErr.Code)
	assert.Contains(t, apiErr.Message, "banana")
	assert.Zero(t, calls.Load())
}

func TestTheEffortNoneTurnsThinkingOffOnOllama(t *testing.T) {
	t.Parallel()

	var chatBody atomic.Value
	rt := showRoundTripper(func(req *http.Request) (*http.Response, error) {
		body, _ := io.ReadAll(req.Body)
		if req.URL.Path == "/api/show" {
			return showHTTPResponse(http.StatusOK, "application/json",
				`{"capabilities":["completion","thinking"],"thinking":{"values":[false,"low","high"],"default":"high"}}`), nil
		}
		chatBody.Store(body)
		return showHTTPResponse(http.StatusOK, "application/x-ndjson",
			`{"model":"m","message":{"role":"assistant","content":"ok"},"done":true,"done_reason":"stop"}`+"\n"), nil
	})
	llm, err := New(WithServerURL("http://ollama.test"), WithModel("m"),
		WithHTTPClient(&http.Client{Transport: rt}))
	require.NoError(t, err)

	resp, err := llm.GenerateContent(t.Context(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
		llms.WithReasoning(llms.ReasoningEffort("none"), 0))
	require.NoError(t, err)

	var got map[string]any
	require.NoError(t, json.Unmarshal(chatBody.Load().([]byte), &got))
	assert.Equal(t, false, got["think"])
	assert.Empty(t, resp.Warnings)
}
