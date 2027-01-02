package openai

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

func TestEverySpellingOfARouteIsSentTheSame(t *testing.T) {
	t.Parallel()

	const gateway, cerebras, openRouter = "http://litellm.internal/v1", "https://api.cerebras.ai/v1", "https://openrouter.ai/api/v1"
	human := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}
	calls := map[string][]llms.CallOption{
		"sampling": {llms.WithTemperature(0.3), llms.WithTopP(0.8)},
		"disable":  {llms.WithReasoningDisabled()},
		"high":     {llms.WithReasoning(llms.ReasoningHigh, 0)},
		"budget":   {llms.WithReasoning("", 2048), llms.WithMaxTokens(8192)},
		"json":     {llms.WithJSONMode()},
	}
	for _, pair := range []struct{ baseURL, written, known string }{
		{gateway, "qwen_cloud/qwen3.6-plus", "qwencloud/qwen3.6-plus"},
		{gateway, "qwen_cloud/deepseek-v4.1-flash", "qwencloud/deepseek-v4.1-flash"},
		{gateway, "qwen_cloud/glm-4.7", "qwencloud/glm-4.7"},
		{gateway, "openai/qwen3.6-plus", "qwen3.6-plus"},
		{gateway, "openai/qwen-plus", "qwen-plus"},
		{gateway, "openai/Qwen/Qwen3.8-27B-FP8", "Qwen/Qwen3.8-27B-FP8"},
		{gateway, "OpenAI/glm-5.2", "glm-5.2"},
		{gateway, "Anthropic/claude-sonnet-5", "anthropic/claude-sonnet-5"},
		{gateway, "OpenAI/claude-sonnet-5", "openai/claude-sonnet-5"},
		{gateway, "Gemini/gemini-3.8-flash", "gemini/gemini-3.8-flash"},
		{cerebras, "zai-glm-4.7", "glm-4.7"},
		{openRouter, "qwen/qwen3.6-flash:nitro", "qwen/qwen3.6-flash"},
	} {
		for name, opts := range calls {
			want := sentFor(t, pair.baseURL, pair.known, human, opts...)
			got := sentFor(t, pair.baseURL, pair.written, human, opts...)
			assert.Equal(t, want, got, "%s, %s, as %s", pair.written, name, pair.known)
		}
	}

	sent := sentFor(t, gateway, "openai/gpt-5.6-terra", human, llms.WithTools([]llms.Tool{astraTool()}), llms.WithReasoning(llms.ReasoningHigh, 0))
	require.Empty(t, sent.err, "LiteLLM moves OpenAI's own models with tools to the Responses API")
	require.Equal(t, "high", sent.body["reasoning_effort"])
	assert.Equal(t, "openai/gpt-5.6-terra", reasoning.RouteOn("openai/gpt-5.6-terra", "litellm.internal"))
}
