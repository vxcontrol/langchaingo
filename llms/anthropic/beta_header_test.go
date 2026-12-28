package anthropic_test

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/anthropic"
)

func TestTwoCallsOfOneSetOfOptionsKeepTheirOwnBetaHeaders(t *testing.T) {
	t.Parallel()

	var shared llms.CallOptions
	for _, option := range []llms.CallOption{anthropic.WithPromptCaching(), anthropic.WithExtendedOutput(), anthropic.WithInterleavedThinking()} {
		option(&shared)
	}
	calls := make([]llms.CallOptions, 2)
	for i, header := range []string{"for-the-first", "for-the-second"} {
		llms.WithOptions(shared)(&calls[i])
		anthropic.WithBetaHeader(header)(&calls[i])
	}

	assert.Contains(t, calls[0].Metadata["anthropic:beta_headers"], "for-the-first")
	assert.Contains(t, calls[1].Metadata["anthropic:beta_headers"], "for-the-second")
	assert.Len(t, calls[0].Metadata["anthropic:beta_headers"], 4)
}
