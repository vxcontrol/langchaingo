package huggingface

import (
	"cmp"
	"os"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/httputil"
	"github.com/vxcontrol/langchaingo/internal/httprr"
	"github.com/vxcontrol/langchaingo/testing/llmtest"
)

func TestLLM(t *testing.T) {
	httprr.SkipIfRecordingMissing(t)
	rr := httprr.OpenForTest(t, httputil.DefaultTransport)
	token := "test-api-key"
	if rr.Recording() {
		token = cmp.Or(os.Getenv(tokenEnvVarName), token)
	}

	llm, err := New(WithModel(defaultModel), WithToken(token), WithHTTPClient(rr.Client()))
	require.NoError(t, err)

	llmtest.TestLLM(t, llm, llmtest.WithoutStreaming())
}
