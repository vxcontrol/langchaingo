package openai

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

func TestOpenWeightsOnAServerOfOnesOwnTakeThinkingThroughTheirTemplate(t *testing.T) {
	t.Parallel()

	const vllm = "http://vllm.internal:8000/v1"
	type levels = map[llms.ReasoningEffort]string
	for _, tc := range []struct {
		baseURL, model, argument string
		sent                     levels
	}{
		{vllm, "Qwen/Qwen4-35B-A3B-FP8", "enable_thinking", levels{"minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh"}},
		{vllm, "Qwen/Qwen3.8-27B-FP8", "enable_thinking", levels{"minimal": "low", "low": "low", "medium": "medium", "high": "xhigh", "xhigh": "xhigh", "max": "xhigh"}},
		{vllm, "zai-org/GLM-5.2-FP8", "enable_thinking", levels{"minimal": "high", "low": "high", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}},
		{vllm, "deepseek-ai/DeepSeek-V4.1-Flash", "enable_thinking", levels{"minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}},
		{vllm, "deepseek-ai/DeepSeek-V4-Pro", "thinking", levels{"low": "low", "high": "high", "max": "max"}},
		{vllm, "Qwen/Qwen3.5-27B", "enable_thinking", levels{"low": "", "high": ""}},
		{vllm, "google/gemma-4-31B-it", "enable_thinking", levels{"high": ""}},
		{vllm, "moonshotai/Kimi-K2.6", "thinking", levels{"high": ""}},
		{gatewayBaseURL, "hosted_vllm/Qwen/Qwen3.8-27B", "enable_thinking", levels{"high": "xhigh"}},
	} {
		body, _ := hostCall(t, tc.baseURL, tc.model)
		assert.NotContains(t, body, "chat_template_kwargs", "%s: thinking unset", tc.model)

		body, warnings := hostCall(t, tc.baseURL, tc.model, llms.WithReasoningDisabled())
		assert.Equal(t, map[string]any{tc.argument: false}, body["chat_template_kwargs"], "%s: off", tc.model)
		assert.NotContains(t, body, "reasoning_effort", "%s: off", tc.model)
		assert.Empty(t, warnings, "%s: off", tc.model)

		for asked, sent := range tc.sent {
			body, warnings := hostCall(t, tc.baseURL, tc.model, llms.WithReasoning(asked, 0))
			assert.Equal(t, map[string]any{tc.argument: true}, body["chat_template_kwargs"], "%s: %s", tc.model, asked)
			if sent == "" {
				assert.NotContains(t, body, "reasoning_effort", "%s: %s", tc.model, asked)
			} else {
				assert.Equal(t, sent, body["reasoning_effort"], "%s: %s", tc.model, asked)
			}
			assert.Equal(t, sent != string(asked), warnings["WithReasoning"].Kind != "", "%s: %s", tc.model, asked)
		}
	}
}

func TestAReleaseNobodyListedTakesTheTemplateOfItsLine(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct{ baseURL, model, argument string }{
		{"http://vllm.internal:8000/v1", "Qwen/Qwen4.1-35B-A3B-FP8", "enable_thinking"},
		{"http://vllm.internal:8000/v1", "deepseek-ai/DeepSeek-V4.2-Flash-FP8", "enable_thinking"},
		{"http://vllm.internal:8000/v1", "deepseek-ai/DeepSeek-V5", "enable_thinking"},
		{"http://vllm.internal:8000/v1", "google/gemma-5-27b-it", "enable_thinking"},
		{"http://vllm.internal:8000/v1", "moonshotai/Kimi-K2.9", "thinking"},
		{gatewayBaseURL, "hosted_vllm/zai-org/GLM-5.5", "enable_thinking"},
	} {
		body, warnings := hostCall(t, tc.baseURL, tc.model, llms.WithReasoningDisabled())
		assert.Equal(t, map[string]any{tc.argument: false}, body["chat_template_kwargs"], tc.model)
		assert.NotContains(t, body, "thinking", tc.model)
		assert.NotContains(t, body, "reasoning_effort", tc.model)
		assert.Equal(t, llms.WarningInherit, warnings["WithModel"].Kind, tc.model)
	}
}

func TestWeightsWhoseTemplateRefusesOffAreRefusedBeforeTheRequest(t *testing.T) {
	t.Parallel()

	const vllm, model = "http://vllm.internal:8000/v1", "Qwen/Qwen3.8-2.4T-A95B"
	doer := &bodyDoer{}
	_, err := newUnitLLM(t, WithBaseURL(vllm), WithModel(model), WithHTTPClient(doer)).GenerateContent(t.Context(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, llms.WithReasoningDisabled())
	require.ErrorAs(t, err, new(*reasoning.ErrReasoningOffUnsupported))
	assert.Empty(t, doer.path)

	body, _ := hostCall(t, vllm, model, llms.WithReasoning(llms.ReasoningHigh, 0))
	assert.Equal(t, "xhigh", body["reasoning_effort"])
	assert.NotContains(t, body, "chat_template_kwargs")
}

func TestThinkingWithoutALevelIsTurnedOnInTheTemplate(t *testing.T) {
	t.Parallel()

	body, _ := hostCall(t, "http://vllm.internal:8000/v1", "google/gemma-4-31B-it", llms.WithAdaptiveReasoning(""))
	assert.Equal(t, map[string]any{"enable_thinking": true}, body["chat_template_kwargs"])
}

func TestTheTemplateArgumentsOfTheCallerStayBesideTheSwitch(t *testing.T) {
	t.Parallel()

	extra := map[string]any{"chat_template_kwargs": map[string]any{"preserve_thinking": true}}
	body, _ := hostCall(t, "http://vllm.internal:8000/v1", "Qwen/Qwen3.8-27B", llms.WithReasoningDisabled(), llms.WithExtraBody(extra))

	assert.Equal(t, map[string]any{"enable_thinking": false, "preserve_thinking": true}, body["chat_template_kwargs"])
}
