package vendorcontracts

import (
	"context"
	"net/http"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

func TestARefusedCallStillSaysWhatTheDoorChanged(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct{ door, host, model string }{
		{"openai", "api.openai.com/v1", "gpt-6.4-sol"},
		{"anthropic", "api.anthropic.com/v1", "claude-opus-5-6"},
		{"googleai", "generativelanguage.googleapis.com", "gemini-3.9-flash"},
		{"vertex", "aiplatform.googleapis.com", "gemini-3.9-flash"},
		{"bedrock", "bedrock-runtime.us-east-1.amazonaws.com", "us.anthropic.claude-opus-5-6"},
		{"ollama", "localhost:11434", "glm-5.5"},
	} {
		stream := llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil })
		for how, opts := range map[string][]llms.CallOption{"whole": nil, "streamed": {stream}} {
			t.Run(tc.door+"/"+how, func(t *testing.T) {
				t.Parallel()

				w := &wire{refuses: reply{http.StatusBadRequest, `{"error":{"type":"invalid_request_error","message":"no such field"},"message":"no such field"}`}.serve}
				model, err := openDoor(tc.door, tc.host, tc.model, w)
				require.NoError(t, err)
				response, err := model.GenerateContent(t.Context(), hello(), opts...)

				require.ErrorContains(t, err, "no such field")
				require.Nil(t, response)
				warnings := llms.WarningsOf(err)
				require.NotEmpty(t, warnings)
				assert.Equal(t, llms.WarningInherit, warnings[0].Kind)
			})
		}
	}

	assert.Empty(t, llms.WarningsOf(nil))
	var none *llms.Warnings
	assert.Equal(t, assert.AnError, none.Explain(assert.AnError), "nothing to explain")
}
