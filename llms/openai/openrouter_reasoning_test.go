package openai

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

func TestOpenRouterTurnsThinkingOffAndTakesAnEffortBesideTools(t *testing.T) {
	t.Parallel()

	tools := llms.WithTools([]llms.Tool{weatherTool()})
	high, off := llms.WithReasoning(llms.ReasoningHigh, 0), llms.WithReasoningDisabled()
	for _, road := range []struct{ baseURL, prefix string }{
		{"https://openrouter.ai/api/v1", ""},
		{"http://litellm.internal:4000/v1", "openrouter/"},
	} {
		for _, tc := range []struct {
			id          string
			off, effort any
		}{
			{"openai/gpt-6-luna", "none", "high"},
			{"openai/gpt-5.6-terra", "none", "high"},
			{"openai/gpt-6.3-astra", nil, "high"},
			{"anthropic/claude-sonnet-5", "none", "high"},
			{"anthropic/claude-opus-5.5", nil, "high"},
			{"deepseek/deepseek-v4-pro", "none", "high"},
			{"moonshotai/kimi-k3", "none", "high"},
			{"qwen/qwen4-max", "none", "high"},
			{"google/gemini-3.8-flash", nil, "high"},
			{"mistralai/mistral-large-4-0", nil, "high"},
			{"x-ai/grok-4.5", nil, "high"},
			{"meta/muse-ember-1.1", "none", "high"},
			{"qwen/qwen3.7-flash", "none", "high"},
			{"qwen/qwen3.7-plus", "none", nil},
			{"z-ai/glm-5.1", "none", nil},
			{"minimax/minimax-m3", "none", nil},
		} {
			model := road.prefix + tc.id

			body, _, err := callRecording(t, road.baseURL, model, off, tools)
			if tc.off == nil {
				var refusal *reasoning.ErrReasoningOffUnsupported
				require.ErrorAs(t, err, &refusal, model)
				assert.Nil(t, body, model)
			} else {
				require.NoError(t, err, model)
				assert.Equal(t, tc.off, body["reasoning_effort"], model)
				assert.NotContains(t, body, "thinking", model)
				assert.NotContains(t, body, "enable_thinking", model)
			}

			body, resp, err := callRecording(t, road.baseURL, model, high, tools)
			require.NoError(t, err, model)
			assert.Equal(t, tc.effort, body["reasoning_effort"], model)
			assert.Equal(t, tc.effort == nil, len(resp.Warnings) > 0, "%s: %v", model, resp.Warnings)

			body, warnings := hostCall(t, road.baseURL, model, llms.WithReasoning("", 2048), llms.WithMaxTokens(16000))
			if tc.effort == nil {
				assert.NotContains(t, body, "reasoning_effort", model)
				assert.NotContains(t, body, "reasoning", model)
				assert.Equal(t, llms.WarningDrop, warnings["WithReasoning"].Kind, model)
			} else {
				assert.Equal(t, "low", body["reasoning_effort"], model)
			}

			body, _, err = callRecording(t, road.baseURL, model, tools)
			require.NoError(t, err, model)
			assert.NotContains(t, body, "reasoning_effort", model)
		}
	}
}
