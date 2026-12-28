package openai

import (
	"net/http"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
)

func TestARequestOverTheContextWindowIsAnOverflow(t *testing.T) {
	t.Parallel()

	for name, body := range map[string]string{
		"by OpenAI's code": `{"error":{"message":"Your input exceeds the context window of this model.",` +
			`"type":"invalid_request_error","param":"input","code":"context_length_exceeded"}}`,
		"by the words OpenAI and Mistral share": `{"object":"error","message":"Prompt 140000 > 131072 maximum context length",` +
			`"type":"invalid_request_prompt_too_long","param":null,"code":"3059"}`,
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			err := gatewayRefusing(t, http.StatusBadRequest, body)

			var overflow *llms.ErrContextOverflow
			require.ErrorAs(t, err, &overflow)
			var refused *llms.APIError
			require.ErrorAs(t, err, &refused)
			require.EqualError(t, err, refused.Error())
		})
	}
}
