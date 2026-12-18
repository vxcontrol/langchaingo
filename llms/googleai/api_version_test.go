package googleai

import (
	"context"
	"net/http"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
)

func TestTheAPIVersionIsV1BetaOnTheGeminiAPIAndV1Beta1OnVertex(t *testing.T) {
	t.Parallel()

	for name, tc := range map[string]struct {
		opts []Option
		url  string
	}{
		"Gemini API": {
			[]Option{WithAPIKey("k")},
			"https://generativelanguage.googleapis.com/v1beta/models/gemini-4-carbon:generateContent",
		},
		"Vertex": {
			[]Option{WithCloudProject("hotel-desk"), WithCloudLocation("europe-west4")},
			"https://europe-west4-aiplatform.googleapis.com/v1beta1/projects/hotel-desk/locations/europe-west4/publishers/google/models/gemini-4-carbon:generateContent",
		},
	} {
		rt := &recordingRoundTripper{}
		llm, err := New(context.Background(),
			append(tc.opts, WithDefaultModel("gemini-4-carbon"), WithHTTPClient(&http.Client{Transport: rt}))...)
		require.NoError(t, err, name)
		_, err = llm.GenerateContent(context.Background(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")})
		require.NoError(t, err, name)
		url, _ := rt.lastPayload(t)
		assert.Equal(t, tc.url, url, name)
	}
}
