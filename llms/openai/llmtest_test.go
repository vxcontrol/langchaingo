package openai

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
	transport := httputil.DefaultTransport
	if base := os.Getenv("OPENAI_BASE_URL"); base != "" {
		transport = &httputil.ApiKeyTransport{Transport: transport, BaseURL: base}
	}
	rr := httprr.OpenForTest(t, transport)
	token := "test-api-key"
	if rr.Recording() {
		token = cmp.Or(os.Getenv(tokenEnvVarName), token)
	}

	llm, err := New(WithModel("gpt-4.1-mini"), WithBaseURL("https://api.openai.com/v1"), WithToken(token), WithHTTPClient(rr.Client()))
	require.NoError(t, err)

	llmtest.TestLLM(t, llm)
}
