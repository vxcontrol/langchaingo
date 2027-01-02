package googleai

import (
	"testing"

	"github.com/vxcontrol/langchaingo/internal/httprr"
	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/testing/llmtest"
)

func TestLLM(t *testing.T) {
	httprr.SkipIfRecordingMissing(t)
	llm := newHTTPRRClient(t, WithDefaultModel("gemini-3.5-flash"))

	llmtest.TestLLM(t, llm, llmtest.WithCallOptions(llms.WithMaxTokens(512)))
}
