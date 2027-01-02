package googleai

import (
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
)

func TestNoFailedRequestShowsTheSecretsOfItsAddress(t *testing.T) {
	t.Parallel()

	exchange := &url.Error{Op: "Post", URL: "https://auth.test/token?client_secret=secret", Err: errors.New("connection refused")}
	client := &http.Client{Transport: validationRoundTripper(func(*http.Request) (*http.Response, error) {
		return nil, fmt.Errorf("no token: %w", exchange)
	})}
	opts := []Option{WithAPIKey("key"), WithDefaultModel("gemini-2.5-flash"), WithHTTPClient(client)}
	llm, err := New(t.Context(), opts...)
	require.NoError(t, err)
	cache, err := NewCachingHelper(t.Context(), opts...)
	require.NoError(t, err)
	said := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}
	image := []llms.MessageContent{{
		Role: llms.ChatMessageTypeHuman, Parts: []llms.ContentPart{llms.ImageURLContent{URL: "http://127.0.0.1:1/x.png?X-Amz-Signature=secret"}},
	}}

	for name, call := range map[string]func() error{
		"an answer":          func() error { _, err := llm.GenerateContent(t.Context(), said); return err },
		"the list of models": func() error { _, err := llm.ListModels(t.Context()); return err },
		"an embedding":       func() error { _, err := llm.CreateEmbedding(t.Context(), []string{"x"}); return err },
		"a new cache": func() error {
			_, err := cache.CreateCachedContent(t.Context(), "gemini-2.5-flash", said, time.Hour, "c")
			return err
		},
		"a cache of an image": func() error {
			_, err := cache.CreateCachedContent(t.Context(), "gemini-2.5-flash", image, time.Hour, "c")
			return err
		},
		"a cache":            func() error { _, err := cache.GetCachedContent(t.Context(), "c"); return err },
		"a cache prolonged":  func() error { _, err := cache.UpdateCachedContent(t.Context(), "c", time.Hour); return err },
		"a cache deleted":    func() error { return cache.DeleteCachedContent(t.Context(), "c") },
		"the list of caches": func() error { _, err := cache.ListCachedContents(t.Context(), 1); return err },
	} {
		err := call()
		require.Error(t, err, name)
		assert.NotContains(t, err.Error(), "secret", name)
	}
}
