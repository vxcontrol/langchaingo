package openai

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

func TestOpenAIChatChoices(t *testing.T) {
	t.Parallel()

	for _, at := range []struct{ baseURL, model string }{
		{"https://openrouter.ai/api/v1", "openai/gpt-6.2-sol"},
		{"https://tenant.openai.azure.com", "gpt-6.2-astra"},
		{"http://litellm.internal/v1", "openai/gpt-6.3-astra"},
		{"https://api.moonshot.ai/v1", "kimi-k3.1-pro"},
	} {
		body, warnings := hostCall(t, at.baseURL, at.model, llms.WithN(1))
		assert.NotContains(t, body, "n", at.baseURL)
		assert.NotContains(t, warnings, "WithN", at.baseURL)
		body, warnings = hostCall(t, at.baseURL, at.model, llms.WithN(3))
		assert.NotContains(t, body, "n", at.baseURL)
		assert.Equal(t, llms.WarningDrop, warnings["WithN"].Kind, at.baseURL)
	}
	for _, baseURL := range []string{"", "https://api.openai.com/v1", "https://eu.api.openai.com/v1", "http://gateway/openai_passthrough/v1"} {
		for _, model := range []string{
			"gpt-5.4-mini", "gpt-5.6-terra", "gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.3-astra",
		} {
			body, warnings := hostCall(t, baseURL, model, llms.WithN(1))
			assert.Contains(t, body, "messages", model)
			assert.NotContains(t, body, "n", "%s on %q", model, baseURL)
			assert.NotContains(t, warnings, "WithN", model)
		}
		for _, model := range []string{"gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.3-astra"} {
			body, warnings := hostCall(t, baseURL, model, llms.WithN(3))
			assert.NotContains(t, body, "n", model)
			assert.Equal(t, llms.WarningDrop, warnings["WithN"].Kind, model)
			assert.Equal(t, "3", warnings["WithN"].Asked, model)
		}
		body, warnings := hostCall(t, baseURL, "gpt-6.1-terra", llms.WithN(3))
		assert.Equal(t, float64(3), body["n"], baseURL)
		assert.NotContains(t, warnings, "WithN", baseURL)
	}
	for _, n := range []int{1, 3} {
		body, warnings := hostCall(t, "http://litellm.internal/v1", "openai/gpt-6.1-terra", llms.WithN(n))
		assert.Equal(t, float64(n), body["n"])
		assert.NotContains(t, warnings, "WithN")
	}
}

func TestGPT6ChatEffortsAndSampling(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.3-astra"} {
		t.Run(model, func(t *testing.T) {
			for asked, sent := range map[llms.ReasoningEffort]string{
				"minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh",
			} {
				body, warnings := hostCall(t, "", model, llms.WithReasoning(asked, 0))
				assert.Equal(t, sent, body["reasoning_effort"], asked)
				if asked == "minimal" {
					assert.Equal(t, llms.WarningClamp, warnings["WithReasoning"].Kind)
				} else {
					assert.NotContains(t, warnings, "WithReasoning", asked)
				}
			}
			for _, tools := range []bool{false, true} {
				opts := []llms.CallOption{llms.WithTemperature(0.5), llms.WithTopP(0.8)}
				if tools {
					opts = append(opts, lookupTool)
				}
				body, warnings := hostCall(t, "", model, opts...)
				if tools {
					assert.Contains(t, body, "input")
					assert.Len(t, body["tools"], 1)
				} else {
					assert.Contains(t, body, "messages")
				}
				assert.NotContains(t, body, "temperature")
				assert.NotContains(t, body, "top_p")
				assert.Equal(t, llms.WarningDrop, warnings["WithTemperature"].Kind)
				assert.Equal(t, llms.WarningDrop, warnings["WithTopP"].Kind)
				assert.NotContains(t, warnings, "WithModel")
			}
		})
	}
}

func TestGPT61TerraOffWithAndWithoutTools(t *testing.T) {
	t.Parallel()

	for _, baseURL := range []string{"https://api.openai.com/v1", "http://gateway/openai_passthrough/v1"} {
		body, warnings := hostCall(t, baseURL, "gpt-6.1-terra", llms.WithReasoningDisabled(), llms.WithTemperature(0.5))
		assert.Equal(t, "none", body["reasoning_effort"])
		assert.Equal(t, 0.5, body["temperature"])
		assert.NotContains(t, warnings, "WithModel")

		body, warnings = hostCall(t, baseURL, "gpt-6.1-terra", lookupTool, llms.WithReasoningDisabled(), llms.WithTopP(0.8))
		assert.Contains(t, body, "input")
		assert.Equal(t, map[string]any{"effort": "none"}, body["reasoning"])
		assert.Len(t, body["tools"], 1)
		assert.Equal(t, 0.8, body["top_p"])
		assert.NotContains(t, warnings, "WithReasoningDisabled")
	}
}

func TestGPT6MandatoryThinking(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.3-astra"} {
		t.Run(model, func(t *testing.T) {
			for _, opts := range [][]llms.CallOption{
				{llms.WithReasoningDisabled()}, {lookupTool, llms.WithReasoningDisabled()}, {llms.WithReasoning("none", 0)},
			} {
				body, _, err := callRecording(t, "", model, append(opts, llms.WithTemperature(0.5), llms.WithTopP(0.8))...)
				var off *reasoning.ErrReasoningOffUnsupported
				assert.ErrorAs(t, err, &off)
				assert.Nil(t, body)
			}
		})
	}
}
