package openai

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
)

func TestAVersionWrittenWithoutItsDotIsTheReleaseItNames(t *testing.T) {
	t.Parallel()

	const azure, gateway = "https://acme.openai.azure.com/openai/v1", "http://litellm.internal/v1"
	const ownServer, fireworks = "http://localhost:8000/v1", "https://api.fireworks.ai/inference/v1"
	human := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}
	calls := map[string][]llms.CallOption{
		"sampling": {llms.WithTemperature(0.3), llms.WithTopP(0.8)},
		"disable":  {llms.WithReasoningDisabled(), llms.WithTemperature(0.3)},
		"high":     {llms.WithReasoning(llms.ReasoningHigh, 0)},
		"max":      {llms.WithReasoning("max", 0)},
		"budget":   {llms.WithReasoning("", 2048), llms.WithMaxTokens(8192)},
		"json":     {llms.WithJSONMode(), llms.WithTemperature(0.3)},
	}
	for _, pair := range []struct{ baseURL, written, release string }{
		{azure, "gpt-5-6-terra", "gpt-5.6-terra"},
		{azure, "gpt-56-terra", "gpt-5.6-terra"},
		{azure, "gpt-5-4-mini-2026-03-17", "gpt-5.4-mini-2026-03-17"},
		{azure, "gpt-4-1", "gpt-4.1"},
		{azure, "gpt-41", "gpt-4.1"},
		{gateway, "claude-sonnet-45", "claude-sonnet-4-5"},
		{gateway, "claude-opus-46-20260205", "claude-opus-4-6-20260205"},
		{gateway, "kimi-k25", "kimi-k2.5"},
		{gateway, "glm-47", "glm-4.7"},
		{gateway, "gemini-25-flash", "gemini-2.5-flash"},
		{gateway, "grok-43", "grok-4.3"},
		{ownServer, "qwen35-27b", "qwen3.5-27b"},
		{fireworks, "accounts/fireworks/models/kimi-k2p6", "accounts/fireworks/models/kimi-k2.6"},
		{fireworks, "accounts/fireworks/models/glm-5p2", "accounts/fireworks/models/glm-5.2"},
	} {
		for name, opts := range calls {
			want := sentFor(t, pair.baseURL, pair.release, human, opts...)
			got := sentFor(t, pair.baseURL, pair.written, human, opts...)
			assert.Equal(t, want, got, "%s, %s, as %s", pair.written, name, pair.release)
		}
	}
}

func TestTwoDigitsThatNameNoReleaseAreAnUnknownModel(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"gpt-71", "claude-opus-99", "kimi-k30", "glm-99", "gemini-20-flash", "qwen32-8b"} {
		sent := sentFor(t, "http://litellm.internal/v1", model,
			[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, llms.WithTemperature(0.3), llms.WithTopP(0.8))
		require.Empty(t, sent.err)
		assert.InDelta(t, 0.3, sent.body["temperature"], 0, model)
		assert.InDelta(t, 0.8, sent.body["top_p"], 0, model)
		assert.Empty(t, sent.warnings, model)
	}
}

func TestFourBitWeightsAreNotTheFourthMinorRelease(t *testing.T) {
	t.Parallel()

	human := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}
	want := sentFor(t, "http://localhost:1234/v1", "mlx-community/GLM-5-8bit", human, llms.WithReasoningDisabled())
	require.Equal(t, map[string]any{"type": "disabled"}, want.body["thinking"])
	assert.Equal(t, want, sentFor(t, "http://localhost:1234/v1", "mlx-community/GLM-5-4bit", human, llms.WithReasoningDisabled()))
}
