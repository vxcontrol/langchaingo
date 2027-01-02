package llms

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

func TestTheLongerOfTwoRegisteredPatternsAnswers(t *testing.T) {
	RegisterReasoningSupport("acme-hint", ReasoningSupport{Known: true})
	RegisterReasoningSupport("acme-hint-think", ReasoningSupport{Known: true, Supported: true})
	t.Cleanup(func() {
		reasoningOverridesMu.Lock()
		defer reasoningOverridesMu.Unlock()
		delete(reasoningOverrides, "acme-hint")
		delete(reasoningOverrides, "acme-hint-think")
	})
	RegisterReasoningSupport("cme-hint-think-", ReasoningSupport{Known: true})
	t.Cleanup(func() {
		reasoningOverridesMu.Lock()
		defer reasoningOverridesMu.Unlock()
		delete(reasoningOverrides, "cme-hint-think-")
	})
	for range 50 {
		assert.True(t, ReasoningSupportFor("acme-hint-think-v1", reasoning.ProviderOpenAI).Supported)
	}
	assert.False(t, ReasoningSupportFor("acme-hint-v1", reasoning.ProviderOpenAI).Supported)
}
