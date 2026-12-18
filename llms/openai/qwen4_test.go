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
		{privateGatewayBaseURL, "dashscope/"}, {privateGatewayBaseURL, "qwen_cloud/"},
	} {
		for _, id := range []string{"qwen4-max", "qwen4-35b-a3b"} {
			model := at.prefix + id
			t.Run(at.baseURL+"/"+model, func(t *testing.T) {
				body, warnings := hostCall(t, at.baseURL, model, llms.WithJSONMode())
				assert.Equal(t, map[string]any{"type": "json_object"}, body["response_format"])
				assert.NotContains(t, body, "enable_thinking")
				assert.NotContains(t, body, "reasoning_effort")
				assert.NotContains(t, body, "thinking_budget")
				assert.NotContains(t, warnings, "WithModel")

				for asked, sent := range map[llms.ReasoningEffort]string{
					"minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh",
				} {
					body, warnings := hostCall(t, at.baseURL, model, llms.WithReasoning(asked, 0))
					assert.Equal(t, sent, body["reasoning_effort"], asked)
					assert.NotContains(t, body, "thinking_budget", asked)
					if string(asked) == sent {
						assert.NotContains(t, warnings, "WithReasoning", asked)
					} else {
						assert.Equal(t, llms.WarningClamp, warnings["WithReasoning"].Kind, asked)
						assert.Equal(t, sent, warnings["WithReasoning"].Sent, asked)
					}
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

func TestQwen4OpenWeightsOutsideDashScope(t *testing.T) {
	t.Parallel()

	for _, baseURL := range []string{"http://vllm.internal:8000/v1", "https://openrouter.ai/api/v1", "https://api.deepinfra.com/v1/openai"} {
		for _, model := range []string{"qwen4-35b-a3b", "Qwen/Qwen4-35B-A3B"} {
			body, warnings := hostCall(t, baseURL, model, lookupTool, llms.WithToolChoice("required"), llms.WithReasoning("medium", 2048))
			assert.Equal(t, "required", body["tool_choice"], model)
			assert.NotContains(t, body, "thinking_budget", model)
			assert.NotContains(t, body, "enable_thinking", model)
			assert.NotContains(t, body, "reasoning_effort", model)
			assert.NotContains(t, warnings, "WithModel", model)
			body, _ = hostCall(t, baseURL, model, llms.WithReasoningDisabled())
			assert.NotContains(t, body, "reasoning_effort", model)
			assert.NotContains(t, body, "enable_thinking", model)
		}
	}
}

func TestDashScopeDeepSeekFlashNamedTool(t *testing.T) {
	t.Parallel()

	named := map[string]any{"type": "function", "function": map[string]any{"name": "lookup"}}
	for _, at := range []struct{ baseURL, prefix string }{
		{modelStudioBaseURL, ""}, {qwenCloudBaseURL, ""},
		{privateGatewayBaseURL, "dashscope/"}, {privateGatewayBaseURL, "qwen_cloud/"},
	} {
		for _, id := range []string{"deepseek-v4.1-flash", "deepseek-v4.1-flash-1214"} {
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
