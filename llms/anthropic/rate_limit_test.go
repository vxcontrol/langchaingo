package anthropic

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
)

func TestARateLimitReachesTheCallerAtOnceWithTheVendorsWords(t *testing.T) {
	t.Parallel()

	calls := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls++
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = io.WriteString(w, `{"type":"error","error":{"type":"rate_limit_error","message":"40,000 input tokens per minute"}}`)
	}))
	t.Cleanup(srv.Close)

	llm, err := New(WithToken("test"), WithBaseURL(srv.URL), WithModel("claude-haiku-4-5"))
	require.NoError(t, err)
	_, err = llm.GenerateContent(context.Background(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")})

	require.ErrorContains(t, err, "429: 40,000 input tokens per minute")
	assert.Equal(t, 1, calls, "the caller owns the retries")
}
