package openai

import (
	"context"
	"encoding/json"
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

func callHost(t *testing.T, baseURL, model string, opts ...llms.CallOption) (map[string]any, error) {
	t.Helper()

	doer := &bodyDoer{}
	llm := newUnitLLM(t, WithBaseURL(baseURL), WithModel(model), WithHTTPClient(doer))
	_, err := llm.GenerateContent(context.Background(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, opts...)
	if doer.body == nil {
		return nil, err
	}
	var body map[string]any
	require.NoError(t, json.Unmarshal(doer.body, &body))
	return body, err
}

func TestMiniMaxEffortReleasesSendTheEffortAndRefuseOff(t *testing.T) {
	t.Parallel()

	const miniMax = "https://api.minimax.io/v1"
	const miniMaxUS = "https://api-us.minimax.io/v1"
	for _, route := range []struct{ baseURL, model string }{
		{miniMax, "MiniMax-M3.1-Flash"},
		{miniMax, "MiniMax-M4"},
		{miniMax, "MiniMax-M4-Highspeed"},
		{miniMaxUS, "MiniMax-M4"},
		{miniMaxUS, "MiniMax-M4-Highspeed"},
	} {
		t.Run(route.model+"@"+route.baseURL, func(t *testing.T) {
			t.Parallel()

			body, err := callHost(t, route.baseURL, route.model, llms.WithReasoning(llms.ReasoningLow, 0))
			require.NoError(t, err, route)
			assert.Equal(t, "low", body["reasoning_effort"], "%s: %v", route.model, body)

			body, err = callHost(t, route.baseURL, route.model, llms.WithReasoning(llms.ReasoningMedium, 0))
			require.NoError(t, err, route)
			assert.Equal(t, "medium", body["reasoning_effort"], "%s: %v", route.model, body)

			body, err = callHost(t, route.baseURL, route.model, llms.WithReasoningDisabled())
			var off *reasoning.ErrReasoningOffUnsupported
			require.ErrorAs(t, err, &off, "%s: %v body %v", route.model, err, body)
			assert.Nil(t, body, "%s: off must fail before the network", route.model)

			body, err = callHost(t, route.baseURL, route.model, llms.WithTemperature(0.3), llms.WithTopP(0.5))
			require.NoError(t, err, route)
			assert.NotContains(t, body, "temperature", "%s: %v", route.model, body)
			assert.NotContains(t, body, "top_p", "%s: %v", route.model, body)
		})
	}

	body, err := callHost(t, miniMax, "MiniMax-M3", llms.WithReasoning(llms.ReasoningLow, 0))
	require.NoError(t, err)
	assert.NotContains(t, body, "reasoning_effort", "MiniMax-M3 ignores reasoning_effort: %v", body)
}

func TestMiniMaxReplaysEarlierReasoningAsReasoningContent(t *testing.T) {
	t.Parallel()

	const miniMax = "http://api.minimax.io/v1"
	for _, model := range []string{"MiniMax-M3", "MiniMax-M3.1-Flash", "MiniMax-M4", "MiniMax-M4-Highspeed"} {
		turns := assistantTurnsSentTo(t, miniMax, model)
		require.Len(t, turns, 2, model)
		assert.Equal(t, "text turn thought", turns[0]["reasoning_content"], model)
		assert.Equal(t, "tool turn thought", turns[1]["reasoning_content"], model)
		assert.Equal(t, "answered in text", turns[0]["content"], model)
		assert.NotContains(t, turns[0]["content"], "<think>", model)
	}

	turns := assistantTurnsSentTo(t, miniMax, "MiniMax-M2.7")
	require.Len(t, turns, 2)
	assert.Equal(t, "<think>text turn thought</think>answered in text", turns[0]["content"])
	assert.NotContains(t, turns[0], "reasoning_content")
}

func TestKimiK31ProOnMoonshotSendsTheK3Wire(t *testing.T) {
	t.Parallel()

	const moonshot = "https://api.moonshot.ai/v1"
	required := llms.WithToolChoice("required")
	tools := llms.WithTools([]llms.Tool{{Type: "function", Function: &llms.FunctionDefinition{
		Name: "lookup", Parameters: map[string]any{"type": "object"},
	}}})

	for _, model := range []string{"kimi-k3.1-pro", "kimi-k3.1-pro-highspeed"} {
		body, err := callHost(t, moonshot, model, llms.WithReasoning(llms.ReasoningLow, 0))
		require.NoError(t, err, model)
		assert.Equal(t, "low", body["reasoning_effort"], "%s: %v", model, body)

		body, err = callHost(t, moonshot, model, llms.WithReasoning(llms.ReasoningHigh, 0))
		require.NoError(t, err, model)
		assert.Equal(t, "high", body["reasoning_effort"], "%s: %v", model, body)

		body, err = callHost(t, moonshot, model, llms.WithReasoning(llms.ReasoningMax, 0))
		require.NoError(t, err, model)
		assert.Equal(t, "max", body["reasoning_effort"], "%s: %v", model, body)

		body, err = callHost(t, moonshot, model, llms.WithReasoning(llms.ReasoningMedium, 0))
		require.NoError(t, err, model)
		assert.Equal(t, "low", body["reasoning_effort"], "%s: Moonshot documents low, high and max: %v", model, body)

		body, err = callHost(t, moonshot, model, llms.WithReasoningDisabled())
		var off *reasoning.ErrReasoningOffUnsupported
		require.ErrorAs(t, err, &off, "%s: %v body %v", model, err, body)
		assert.Nil(t, body, model)

		body, err = callHost(t, moonshot, model, llms.WithTemperature(0.3), llms.WithTopP(0.2))
		require.NoError(t, err, model)
		assert.NotContains(t, body, "temperature", "%s: %v", model, body)
		assert.NotContains(t, body, "top_p", "%s: %v", model, body)

		body, err = callWithATool(t, moonshot, model, tools, required)
		require.NoError(t, err, model)
		assert.Equal(t, "required", body["tool_choice"], "%s: %v", model, body)
	}
}

func TestKimiK3AndK31OnDashScopeTakeTheHostContract(t *testing.T) {
	t.Parallel()

	hosts := []string{
		"https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
		"https://maas.qwencloudapi.com/compatible-mode/v1",
	}
	for _, host := range hosts {
		for _, model := range []string{"kimi-k3.1-pro", "kimi-k3.1-pro-highspeed"} {
			body, err := callHost(t, host, model, llms.WithReasoning(llms.ReasoningMedium, 0))
			require.NoError(t, err, "%s %s", host, model)
			assert.Equal(t, "medium", body["reasoning_effort"], "%s %s: %v", host, model, body)

			body, err = callHost(t, host, model, llms.WithReasoningDisabled())
			require.NoError(t, err, "%s %s: %v", host, model, err)
			assert.Equal(t, false, body["enable_thinking"], "%s %s: %v", host, model, body)

			body, err = callHost(t, host, model, llms.WithJSONMode())
			require.NoError(t, err, "%s %s", host, model)
			assert.Equal(t, map[string]any{"type": "json_object"}, body["response_format"], "%s %s: %v", host, model, body)
		}

		body, err := callHost(t, host, "kimi-k3", llms.WithReasoningDisabled())
		require.NoError(t, err, "%s kimi-k3: %v", host, err)
		assert.Equal(t, false, body["enable_thinking"], "%s kimi-k3: %v", host, body)

		body, err = callHost(t, host, "kimi-k3", llms.WithJSONMode())
		require.NoError(t, err, host)
		assert.Equal(t, map[string]any{"type": "json_object"}, body["response_format"], "%s kimi-k3: %v", host, body)

		body, err = callHost(t, host, "kimi-k3", llms.WithReasoning(llms.ReasoningMedium, 0))
		require.NoError(t, err, host)
		assert.Equal(t, "low", body["reasoning_effort"], "%s kimi-k3 documents low, high and max: %v", host, body)
	}

	for _, model := range []string{"kimi-k3", "kimi-k3.1-pro"} {
		onHost := llms.ReasoningSupportFor(reasoning.DashScopeRoute(model, "dashscope-intl.aliyuncs.com"), reasoning.ProviderOpenAI)
		assert.False(t, onHost.CannotDisable, "%s: the hint agrees with the wire on DashScope", model)
		onVendor := llms.ReasoningSupportFor(reasoning.DashScopeRoute(model, "api.moonshot.ai"), reasoning.ProviderOpenAI)
		assert.True(t, onVendor.CannotDisable, "%s: Moonshot's own API keeps thinking on", model)
	}

	body, err := callHost(t, "https://api.moonshot.ai/v1", "kimi-k3", llms.WithReasoningDisabled())
	var off *reasoning.ErrReasoningOffUnsupported
	require.ErrorAs(t, err, &off, "Moonshot K3 still refuses off: %v body %v", err, body)
}

func TestGLM54SendsItsOwnReleaseWire(t *testing.T) {
	t.Parallel()

	const zai = "https://api.z.ai/api/paas/v4"
	const dashScope = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
	const qwenCloud = "https://maas.qwencloudapi.com/compatible-mode/v1"
	const mistral = "https://api.mistral.ai/v1"

	for _, route := range []struct{ baseURL, model string }{
		{zai, "glm-5.4"},
		{dashScope, "glm-5.4"},
		{qwenCloud, "glm-5.4"},
		{mistral, "zai-glm-5-4"},
	} {
		body, err := callHost(t, route.baseURL, route.model, llms.WithReasoning(llms.ReasoningLow, 0))
		require.NoError(t, err, route)
		assert.Equal(t, "low", body["reasoning_effort"], "%v: %v", route, body)

		body, err = callHost(t, route.baseURL, route.model, llms.WithReasoning(llms.ReasoningHigh, 0))
		require.NoError(t, err, route)
		assert.Equal(t, "high", body["reasoning_effort"], "%v: %v", route, body)

		body, err = callHost(t, route.baseURL, route.model, llms.WithReasoning(llms.ReasoningMax, 0))
		require.NoError(t, err, route)
		assert.Equal(t, "max", body["reasoning_effort"], "%v: %v", route, body)

		body, err = callHost(t, route.baseURL, route.model, llms.WithReasoning(llms.ReasoningMedium, 0))
		require.NoError(t, err, route)
		assert.Equal(t, "low", body["reasoning_effort"], "%v: %v", route, body)

		body, err = callHost(t, route.baseURL, route.model, llms.WithReasoningDisabled())
		var off *reasoning.ErrReasoningOffUnsupported
		require.ErrorAs(t, err, &off, "%v: %v body %v", route, err, body)
		assert.Nil(t, body, "%v: off must fail before the network", route)
	}
}

func TestGLM54TakesTheFormatsAndToolsItsHostDocuments(t *testing.T) {
	t.Parallel()

	const zai = "https://api.z.ai/api/paas/v4"
	required := llms.WithToolChoice("required")
	tools := llms.WithTools([]llms.Tool{{Type: "function", Function: &llms.FunctionDefinition{
		Name: "lookup", Parameters: map[string]any{"type": "object"},
	}}})

	body, err := callHost(t, zai, "glm-5.4", llms.WithJSONMode())
	require.NoError(t, err)
	assert.Equal(t, map[string]any{"type": "json_object"}, body["response_format"], "%v", body)

	llm := newUnitLLM(t, WithModel("glm-5.4"), WithBaseURL(zai))
	var opts llms.CallOptions
	llms.WithStructuredOutput(llms.StructuredOutputConfig{Name: "s", Schema: objectSchema()})(&opts)
	_, err = llm.createChatRequest(nil, opts, nil, false, nil)
	var unsup *llms.ErrStructuredOutputUnsupported
	require.ErrorAs(t, err, &unsup, "glm-5.4 on Z.ai takes no schema: %v", err)

	body, err = callWithATool(t, zai, "glm-5.4", tools, required)
	var forced *reasoning.ErrForcedToolChoiceUnsupported
	require.True(t, errors.As(err, &forced), "glm-5.4 on Z.ai: %v", err)
	assert.Nil(t, body, "forced tool choice must fail before the network")

	turns := assistantTurnsSentTo(t, "http://api.z.ai/api/paas/v4", "glm-5.4")
	require.Len(t, turns, 2)
	assert.Equal(t, "text turn thought", turns[0]["reasoning_content"])
	assert.Equal(t, "tool turn thought", turns[1]["reasoning_content"])

	for _, host := range []string{
		"https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
		"https://maas.qwencloudapi.com/compatible-mode/v1",
	} {
		body, err = callHost(t, host, "glm-5.4", llms.WithJSONMode())
		require.NoError(t, err, host)
		assert.NotContains(t, body, "response_format", "%s glm-5.4: structured-output lists omit it: %v", host, body)
	}
}
