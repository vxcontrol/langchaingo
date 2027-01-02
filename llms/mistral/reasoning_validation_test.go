package mistral

import (
	"context"
	"io"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

type mistralRoundTripper func(*http.Request) (*http.Response, error)

func (fn mistralRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	return fn(req)
}

func withMistralDefaultTransport(t *testing.T, rt http.RoundTripper) {
	t.Helper()
	orig := http.DefaultTransport
	http.DefaultTransport = rt
	t.Cleanup(func() { http.DefaultTransport = orig })
}

func mistralOKResponse() *http.Response {
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": {"application/json"}},
		Body: io.NopCloser(strings.NewReader(
			`{"id":"x","object":"chat.completion","created":1,"model":"mistral-small-latest",` +
				`"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],` +
				`"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`)),
	}
}

func TestAnUnknownEffortIsRefusedBeforeTheRequestIsSent(t *testing.T) {
	var calls atomic.Int32
	withMistralDefaultTransport(t, mistralRoundTripper(func(req *http.Request) (*http.Response, error) {
		calls.Add(1)
		_, _ = io.Copy(io.Discard, req.Body)
		return mistralOKResponse(), nil
	}))

	m, err := New(WithAPIKey("k"), WithEndpoint("http://mistral.test"), WithModel("mistral-small-latest"))
	require.NoError(t, err)

	_, err = m.GenerateContent(context.Background(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
		llms.WithReasoning("banana", 0))

	var apiErr *llms.Error
	require.ErrorAs(t, err, &apiErr)
	assert.Equal(t, llms.ErrCodeInvalidRequest, apiErr.Code)
	assert.Contains(t, apiErr.Message, "banana")
	assert.Zero(t, calls.Load())
}

func TestTheEffortNoneReadsAsReasoningOffOnMistral(t *testing.T) {
	var calls atomic.Int32
	withMistralDefaultTransport(t, mistralRoundTripper(func(req *http.Request) (*http.Response, error) {
		calls.Add(1)
		_, _ = io.Copy(io.Discard, req.Body)
		return mistralOKResponse(), nil
	}))

	forced, err := New(WithAPIKey("k"), WithEndpoint("http://mistral.test"), WithModel("mistral-large-4"))
	require.NoError(t, err)

	_, err = forced.GenerateContent(context.Background(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
		llms.WithReasoning(llms.ReasoningEffort("none"), 0))

	var refusal *reasoning.ErrReasoningOffUnsupported
	require.ErrorAs(t, err, &refusal)
	assert.Equal(t, "mistral-large-4", refusal.Model)
	assert.Zero(t, calls.Load())

	optional, err := New(WithAPIKey("k"), WithEndpoint("http://mistral.test"), WithModel("mistral-small-latest"))
	require.NoError(t, err)

	resp, err := optional.GenerateContent(context.Background(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
		llms.WithReasoning(llms.ReasoningEffort("none"), 0))
	require.NoError(t, err)
	assert.Empty(t, resp.Warnings)
	assert.Equal(t, int32(1), calls.Load())
}
