package openai

import (
	"context"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

func TestDashScopeRulesForABareQwenNameHoldOnlyWhereDashScopeServesIt(t *testing.T) {
	t.Parallel()

	const dashScope = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
	high := llms.WithReasoning(llms.ReasoningHigh, 0)
	for _, baseURL := range []string{"http://vllm.internal:8000/v1", "http://localhost:1234/v1"} {
		for _, tc := range []struct {
			model string
			opts  []llms.CallOption
		}{
			{"qwen3-32b", []llms.CallOption{high}},
			{"qwen3-32b", nil},
			{"qwen-plus", nil},
			{"qwen3.5-27b", []llms.CallOption{high}},
		} {
			body, _ := hostCall(t, baseURL, tc.model, tc.opts...)
			require.NotContains(t, body, "enable_thinking", "%s on %s: %v", tc.model, baseURL, body)
		}
	}

	llm := newUnitLLM(t, WithBaseURL(dashScope), WithModel("qwen3-32b"), WithHTTPClient(&bodyDoer{}))
	_, err := llm.GenerateContent(context.Background(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, high)
	var streamOnly *reasoning.ErrThinkingRequiresStream
	require.ErrorAs(t, err, &streamOnly, "DashScope serves qwen3-32b thinking only on a stream")

	body, _ := hostCall(t, dashScope, "qwen3-32b")
	require.Equal(t, false, body["enable_thinking"], "%v", body)
	body, _ = hostCall(t, dashScope, "qwen-plus", high)
	require.Equal(t, true, body["enable_thinking"], "%v", body)
}

func TestABareQwenNameOnAPrivateHostKeepsWhatAGatewayPassesOnToDashScope(t *testing.T) {
	t.Parallel()

	const gateway = "http://litellm.internal:4000/v1"
	budget := llms.WithReasoning("", 2048)
	for _, model := range []string{"qwen-plus", "qwen-flash", "qwen3-max", "qwen3-vl-plus"} {
		body, _ := hostCall(t, gateway, model, llms.WithReasoning(llms.ReasoningHigh, 0))
		require.Equal(t, true, body["enable_thinking"], model)
		body, warnings := hostCall(t, gateway, model, budget)
		require.Equal(t, true, body["enable_thinking"], model)
		require.EqualValues(t, 2048, body["thinking_budget"], model)
		require.NotContains(t, warnings, "WithReasoning", model)
	}
	for _, model := range []string{"qwen3.5-27b", "qwen3.6-plus", "qwen3.7-max", "qwen3.8-max"} {
		body, _ := hostCall(t, gateway, model, budget)
		require.EqualValues(t, 2048, body["thinking_budget"], model)
		require.NotContains(t, body, "enable_thinking", model)
	}
	for _, model := range []string{"Qwen/Qwen3.5-27B", "qwen3.5:27b", "hosted_vllm/Qwen/Qwen3.5-27B"} {
		body, warnings := hostCall(t, gateway, model, budget)
		require.NotContains(t, body, "thinking_budget", model)
		require.Equal(t, llms.WarningDrop, warnings["WithReasoning"].Kind, model)
	}
}

func TestTheDepthInTheExtraBodyIsTheOnlyOneModelStudioGets(t *testing.T) {
	t.Parallel()

	const gateway = "http://litellm.internal:4000/v1"
	high, budget := llms.WithReasoning(llms.ReasoningHigh, 0), llms.WithReasoning("", 2048)
	for _, model := range []string{"dashscope/qwen3.6-flash", "qwen3.6-flash", "qwencloud/qwen3.8-max", "dashscope/qwen4-max"} {
		body, warnings := hostCall(t, gateway, model, high, llms.WithExtraBody(map[string]any{"thinking_budget": 1024}))
		require.NotContains(t, body, "reasoning_effort", model)
		require.EqualValues(t, 1024, body["thinking_budget"], model)
		require.Equal(t, llms.WarningDrop, warnings["WithReasoning"].Kind, model)

		body, warnings = hostCall(t, gateway, model, budget, llms.WithExtraBody(map[string]any{"reasoning_effort": "low"}))
		require.NotContains(t, body, "thinking_budget", model)
		require.Equal(t, "low", body["reasoning_effort"], model)
		require.Equal(t, "2048 tokens", warnings["WithReasoning"].Asked, model)
	}

	body, _ := hostCall(t, gateway, "dashscope/qwen-plus", high, llms.WithExtraBody(map[string]any{"thinking_budget": 1024}))
	require.Equal(t, true, body["enable_thinking"])
	body, _ = hostCall(t, gateway, "openai/gpt-5.4", budget, llms.WithExtraBody(map[string]any{"thinking_budget": 1024}))
	require.Contains(t, body, "reasoning_effort")
}

func TestAGatewaysNameForQwen36FlashNeverCarriesMax(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"qwen3.6-flash", "dashscope/qwen3.6-flash"} {
		body, warnings := hostCall(t, "http://litellm.internal:4000/v1", model, llms.WithReasoning(llms.ReasoningMax, 0))
		require.Equal(t, "xhigh", body["reasoning_effort"], model)
		require.Equal(t, llms.WarningClamp, warnings["WithReasoning"].Kind, model)
	}
}
