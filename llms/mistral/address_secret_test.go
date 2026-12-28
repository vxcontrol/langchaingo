package mistral

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

func TestAFailedRequestKeepsTheSecretsOfItsAddress(t *testing.T) {
	t.Parallel()

	for _, address := range []string{"http://127.0.0.1:1/?token=secret", "http://user:secret%Pass@host"} {
		model, err := New(WithEndpoint(address), WithAPIKey("key"), WithMaxRetries(1))
		require.NoError(t, err)

		_, err = model.CreateEmbedding(t.Context(), []string{"x"})
		require.Error(t, err)
		assert.NotContains(t, err.Error(), "secret", address)

		for _, opts := range [][]llms.CallOption{nil, {llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil })}} {
			_, err = llms.GenerateFromSinglePrompt(t.Context(), model, "hello", opts...)
			require.Error(t, err)
			assert.NotContains(t, err.Error(), "secret", address)
		}
	}
}
