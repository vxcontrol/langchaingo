package anthropic

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
)

func TestARateLimitReachesTheCallerAtOnceWithTheVendorsWords(t *testing.T) {
	t.Parallel()

	calls := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls++
		w.Header().Set("Retry-After", "12")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = io.WriteString(w, `{"type":"error","error":{"type":"rate_limit_error","message":"40,000 input tokens per minute"}}`)
	}))
	t.Cleanup(srv.Close)

	llm, err := New(WithToken("test"), WithBaseURL(srv.URL), WithModel("claude-haiku-4-5"))
	require.NoError(t, err)
	_, err = llm.GenerateContent(context.Background(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")})

	require.ErrorContains(t, err, "429: 40,000 input tokens per minute")
	assert.Equal(t, 1, calls, "the caller owns the retries")
	var refusal *llms.APIError
	require.ErrorAs(t, err, &refusal)
	assert.Equal(t, llms.APIError{
		StatusCode: 429, Message: "40,000 input tokens per minute", Type: "rate_limit_error", RetryAfter: 12 * time.Second,
	}, *refusal)
}

func TestASpendCapIsToldFromARateLimit(t *testing.T) {
	t.Parallel()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = io.WriteString(w, `{"type":"error","error":{"type":"rate_limit_error","message":"You have reached your API usage limits",`+
			`"details":{"error_code":"enforced_spend_limit_reached"}}}`)
	}))
	t.Cleanup(srv.Close)

	llm, err := New(WithToken("test"), WithBaseURL(srv.URL), WithModel("claude-haiku-4-5"))
	require.NoError(t, err)
	_, err = llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")})

	var refusal *llms.APIError
	require.ErrorAs(t, err, &refusal)
	assert.Equal(t, "enforced_spend_limit_reached", refusal.Code)
	assert.Zero(t, refusal.RetryAfter)
}
