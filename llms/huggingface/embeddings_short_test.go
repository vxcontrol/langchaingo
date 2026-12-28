package huggingface

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
)

func TestCreateEmbeddingRefusesAShortAnswer(t *testing.T) {
	t.Parallel()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `[[0.1,0.2]]`)
	}))
	t.Cleanup(srv.Close)

	llm, err := New(WithToken("t"), WithURL(srv.URL))
	require.NoError(t, err)

	emb, err := llm.CreateEmbedding(t.Context(), []string{"one", "two"}, "m", "feature-extraction")
	require.ErrorIs(t, err, ErrUnexpectedResponseLength)
	require.Nil(t, emb)
}

func TestAFailedHuggingFaceCallKeepsTheSecretsOfItsAddress(t *testing.T) {
	t.Parallel()

	refusing := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusBadGateway)
	}))
	t.Cleanup(refusing.Close)
	for _, address := range []string{
		strings.Replace(refusing.URL, "http://", "http://user:secret@", 1), "http://127.0.0.1:1/?token=secret", "http://user:secret%Pass@host",
	} {
		llm, err := New(WithToken("t"), WithURL(address), WithModel("m"))
		require.NoError(t, err)

		_, err = llm.CreateEmbedding(t.Context(), []string{"hi"}, "m", "feature-extraction")
		require.Error(t, err)
		assert.NotContains(t, err.Error(), "secret", address)
		_, err = llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")})
		require.Error(t, err)
		assert.NotContains(t, err.Error(), "secret", address)
	}
}
