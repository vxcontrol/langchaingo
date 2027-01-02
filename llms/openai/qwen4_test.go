package openai

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

func TestQwen4Thinking(t *testing.T) {
	t.Parallel()

	named := map[string]any{"type": "function", "function": map[string]any{"name": "lookup"}}
	for _, at := range []struct{ baseURL, prefix string }{
		{modelStudioBaseURL, ""}, {qwenCloudBaseURL, ""},
		{privateGatewayBaseURL, "dashscope/"}, {privateGatewayBaseURL, "qwencloud/"}, {privateGatewayBaseURL, "qwen_ai_platform/"},
	} {
		for _, id := range []string{"qwen4-max", "qwen4-35b-a3b", "qwen4-max-2026-11-16", "qwen4-max-latest"} {
			model := at.prefix + id
			t.Run(at.baseURL+"/"+model, func(t *testing.T) {
				body, warnings := hostCall(t, at.baseURL, model, llms.WithJSONMode())
				assert.Equal(t, map[string]any{"type": "json_object"}, body["response_format"])
				assert.NotContains(t, body, "enable_thinking")
				assert.NotContains(t, body, "reasoning_effort")
				assert.NotContains(t, body, "thinking_budget")
				assert.NotContains(t, warnings, "WithModel")

				for _, asked := range []llms.ReasoningEffort{"minimal", "low", "medium", "high", "xhigh", "max"} {
					body, warnings := hostCall(t, at.baseURL, model, llms.WithReasoning(asked, 0))
					assert.Equal(t, string(asked), body["reasoning_effort"])
					assert.NotContains(t, body, "thinking_budget", asked)
					assert.NotContains(t, warnings, "WithReasoning", asked)
				}

				body, warnings = hostCall(t, at.baseURL, model, llms.WithMaxTokens(8192), llms.WithReasoning("", 6000))
				assert.Equal(t, float64(8192), body["max_tokens"])
				assert.Equal(t, float64(5461), body["thinking_budget"])
				assert.NotContains(t, body, "reasoning_effort")
				assert.Equal(t, llms.WarningClamp, warnings["WithReasoning"].Kind)
				assert.Equal(t, "5461 tokens", warnings["WithReasoning"].Sent)

				body, warnings = hostCall(t, at.baseURL, model, llms.WithReasoning("high", 2048))
				assert.Equal(t, float64(2048), body["thinking_budget"])
				assert.NotContains(t, body, "reasoning_effort")
				assert.Equal(t, llms.WarningDrop, warnings["WithReasoning"].Kind)
				assert.Equal(t, "high", warnings["WithReasoning"].Asked)

				for _, choice := range []any{"required", named} {
					body, err := callWithATool(t, at.baseURL, model, llms.WithToolChoice(choice))
					var forced *reasoning.ErrForcedToolChoiceUnsupported
					assert.ErrorAs(t, err, &forced)
					assert.Nil(t, body)
				}
				body, err := callWithATool(t, at.baseURL, model, llms.WithReasoningDisabled(), llms.WithToolChoice(named))
				require.NoError(t, err)
				assert.Equal(t, "none", body["reasoning_effort"])
				assert.Equal(t, named, body["tool_choice"])
			})
		}
	}
}

func TestQwen36FlashTakesTheEffortItsHostDocuments(t *testing.T) {
	t.Parallel()

	for _, baseURL := range []string{modelStudioBaseURL, qwenCloudBaseURL} {
		for _, asked := range []llms.ReasoningEffort{"minimal", "low", "medium", "high", "xhigh"} {
			body, warnings := hostCall(t, baseURL, "qwen3.6-flash", llms.WithReasoning(asked, 0))
			assert.Equal(t, string(asked), body["reasoning_effort"], baseURL)
			assert.NotContains(t, warnings, "WithReasoning", asked)
		}
		body, warnings := hostCall(t, baseURL, "qwen3.6-flash", llms.WithReasoning("low", 2048))
		assert.Equal(t, float64(2048), body["thinking_budget"])
		assert.NotContains(t, body, "reasoning_effort", "Model Studio refuses the two fields together")
		assert.Equal(t, llms.WarningDrop, warnings["WithReasoning"].Kind)

		body, warnings = hostCall(t, baseURL, "qwen3.6-flash-2026-04-16", llms.WithReasoning("low", 0))
		assert.NotContains(t, body, "reasoning_effort", "the reference names the alias only")
		assert.Equal(t, llms.WarningDrop, warnings["WithReasoning"].Kind)
	}
}

func TestQwen4OpenWeightsOutsideDashScope(t *testing.T) {
	t.Parallel()

	for _, at := range []struct{ baseURL, model string }{
		{"https://api.deepinfra.com/v1/openai", "qwen4-35b-a3b"},
		{"https://api.deepinfra.com/v1/openai", "Qwen/Qwen4-35B-A3B"},
	} {
		body, warnings := hostCall(t, at.baseURL, at.model, lookupTool, llms.WithToolChoice("required"), llms.WithReasoning("medium", 2048))
		assert.Equal(t, "required", body["tool_choice"], at)
		assert.NotContains(t, body, "thinking_budget", at)
		assert.NotContains(t, body, "enable_thinking", at)
		assert.NotContains(t, body, "chat_template_kwargs", at)
		assert.NotContains(t, body, "reasoning_effort", at)
		assert.NotContains(t, warnings, "WithModel", at)
		body, _ = hostCall(t, at.baseURL, at.model, llms.WithReasoningDisabled())
		assert.NotContains(t, body, "reasoning_effort", at)
		assert.NotContains(t, body, "enable_thinking", at)
		assert.NotContains(t, body, "chat_template_kwargs", at)
	}
	for _, model := range []string{"qwen4-35b-a3b", "qwen/qwen4-35b-a3b", "qwen/qwen4-max"} {
		body, warnings := hostCall(t, "https://openrouter.ai/api/v1", model, lookupTool, llms.WithToolChoice("required"), llms.WithReasoning("medium", 2048))
		assert.Equal(t, "required", body["tool_choice"], model)
		assert.Equal(t, "medium", body["reasoning_effort"], model)
		assert.NotContains(t, body, "thinking_budget", model)
		assert.NotContains(t, body, "enable_thinking", model)
		assert.NotContains(t, warnings, "WithModel", model)
		body, _ = hostCall(t, "https://openrouter.ai/api/v1", model, llms.WithReasoningDisabled())
		assert.Equal(t, "none", body["reasoning_effort"], model)
		assert.NotContains(t, body, "enable_thinking", model)
	}
}

func TestABareQwen4OnAPrivateHostKeepsWhatAGatewayPassesOnToDashScope(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"qwen4-max", "openai/qwen4-max", "qwen4-35b-a3b", "qwen4-max-2026-11-16", "qwen4-flash"} {
		body, warnings := hostCall(t, privateGatewayBaseURL, model, lookupTool, llms.WithToolChoice("required"), llms.WithReasoning("medium", 0))
		assert.Equal(t, "medium", body["reasoning_effort"], model)
		assert.Equal(t, "required", body["tool_choice"], model)
		assert.NotContains(t, warnings, "WithReasoning", model)

		body, warnings = hostCall(t, privateGatewayBaseURL, model, llms.WithReasoning("", 2048))
		assert.EqualValues(t, 2048, body["thinking_budget"], model)
		assert.NotContains(t, warnings, "WithReasoning", model)

		body, warnings = hostCall(t, privateGatewayBaseURL, model, llms.WithReasoningDisabled())
		assert.Equal(t, "none", body["reasoning_effort"], model)
		assert.NotContains(t, warnings, "WithReasoningDisabled", model)
	}
}

func TestDashScopeDeepSeekFlashNamedTool(t *testing.T) {
	t.Parallel()

	named := map[string]any{"type": "function", "function": map[string]any{"name": "lookup"}}
	for _, at := range []struct{ baseURL, prefix string }{
		{modelStudioBaseURL, ""}, {qwenCloudBaseURL, ""},
		{privateGatewayBaseURL, "dashscope/"}, {privateGatewayBaseURL, "qwencloud/"}, {privateGatewayBaseURL, "qwen_ai_platform/"},
	} {
		for _, id := range []string{"deepseek-v4.1-flash", "deepseek-v4.1-flash-1017", "deepseek-v4.1-flash-1214", "deepseek-v4.2-flash"} {
			model := at.prefix + id
			t.Run(at.baseURL+"/"+model, func(t *testing.T) {
				body, err := callWithATool(t, at.baseURL, model, llms.WithReasoning("high", 0), llms.WithToolChoice(named))
				require.NoError(t, err)
				assert.Equal(t, "high", body["reasoning_effort"])
				assert.Equal(t, named, body["tool_choice"])
			})
		}
	}
}
