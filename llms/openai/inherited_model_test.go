package openai

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

var lookupTool = llms.WithTools([]llms.Tool{{Type: "function", Function: &llms.FunctionDefinition{
	Name: "lookup", Parameters: map[string]any{"type": "object"},
}}})

func requireInherited(t *testing.T, warnings map[string]llms.Warning, option string) {
	t.Helper()
	require.Equal(t, llms.WarningInherit, warnings[option].Kind, "%s: %v", option, warnings)
}

func TestAnUnlistedVersionIsSentWhatItsReleaseWouldRefuse(t *testing.T) {
	t.Parallel()

	tools := lookupTool
	inherited := func(warnings map[string]llms.Warning, option string) {
		t.Helper()
		requireInherited(t, warnings, option)
	}

	chatTools := llms.WithExtraBody(map[string]any{"tools": []any{map[string]any{"type": "function", "function": map[string]any{"name": "lookup"}}}})
	body, warnings := hostCall(t, "https://api.openai.com/v1", "gpt-6.3-sol", chatTools)
	require.Len(t, body["tools"], 1)
	inherited(warnings, "WithTools")

	body, warnings = hostCall(t, "https://api.x.ai/v1", "grok-4.8", llms.WithReasoningDisabled())
	require.Equal(t, "none", body["reasoning_effort"], "grok-4.3 is the newest grok that documents none")
	inherited(warnings, "WithReasoningDisabled")
	require.Equal(t, "off", warnings["WithReasoningDisabled"].Sent)

	body, _ = hostCall(t, "https://api.z.ai/api/paas/v4", "glm-6", llms.WithReasoningDisabled())
	thinking, _ := body["thinking"].(map[string]any)
	require.Equal(t, "disabled", thinking["type"], "glm-5.2 is the newest GLM that documents a disable: %v", body)

	body, _ = hostCall(t, "https://api.mistral.ai/v1", "zai-glm-6", llms.WithReasoningDisabled())
	require.NotContains(t, body, "thinking", "Mistral's GLM releases turn thinking off by omission: %v", body)

	body, _ = hostCall(t, "https://api.openai.com/v1", "gpt-5.7", tools, llms.WithReasoning(llms.ReasoningHigh, 0))
	require.Equal(t, map[string]any{"effort": "high"}, body["reasoning"], "gpt-5.6 reasons with tools through Responses")
	require.Len(t, body["tools"], 1)

	body, warnings = hostCall(t, "https://api.moonshot.ai/v1", "kimi-k2.8", tools, llms.WithToolChoice("required"))
	require.Equal(t, "required", body["tool_choice"])
	inherited(warnings, "WithToolChoice")

	llm := newUnitLLM(t, WithBaseURL("https://api.openai.com/v1"), WithModel("gpt-5.7-cyber"), WithHTTPClient(&bodyDoer{}))
	resp, err := llm.GenerateContent(context.Background(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")})
	require.NoError(t, err)
	var model []llms.Warning
	for _, w := range resp.Warnings {
		if w.Kind == llms.WarningInherit && w.Option == "WithModel" {
			model = append(model, w)
		}
	}
	require.Len(t, model, 1, "the release it follows, whose Responses takes it: %v", resp.Warnings)
}

func TestAnUnlistedClaudeOnTheOpenAIDoorIsSentWhatItsReleaseWouldRefuse(t *testing.T) {
	t.Parallel()

	for _, route := range []struct{ baseURL, model string }{
		{"https://openrouter.ai/api/v1", "anthropic/claude-sonnet-6"},
		{"https://openrouter.ai/api/v1", "anthropic/claude-opus-6"},
	} {
		body, warnings := hostCall(t, route.baseURL, route.model, llms.WithReasoningDisabled())
		require.Equal(t, "none", body["reasoning_effort"], route.model)
		require.NotContains(t, body, "thinking", route.model)
		requireInherited(t, warnings, "WithReasoningDisabled")
		require.Equal(t, "off", warnings["WithReasoningDisabled"].Sent, route.model)
	}
	body, warnings := hostCall(t, "https://api.anthropic.com/v1", "claude-sonnet-6", llms.WithReasoningDisabled())
	require.NotContains(t, body, "thinking", "claude-sonnet-6: the host carries no thinking object: %v", body)
	requireInherited(t, warnings, "WithReasoningDisabled")
	require.Empty(t, warnings["WithReasoningDisabled"].Sent)

	for _, choice := range []any{"required", llms.ToolChoice{Type: "required"}, map[string]any{"type": "required"}} {
		body, warnings := hostCall(t, "http://litellm.internal/v1", "anthropic/claude-sonnet-6", lookupTool,
			llms.WithToolChoice(choice))
		require.Equal(t, "required", body["tool_choice"], "%#v", choice)
		requireInherited(t, warnings, "WithToolChoice")
		require.Equal(t, "required", warnings["WithToolChoice"].Sent, "%#v", choice)
	}
}

func TestAnInheritedBudgetRefusalLeavesTheBudgetOffTheWire(t *testing.T) {
	t.Parallel()

	body, warnings := hostCall(t, "http://litellm.internal/v1", "moonshot/kimi-k2.8", llms.WithReasoning("", 4096))
	require.Equal(t, "moonshot/kimi-k2.8", body["model"])
	for _, field := range []string{"thinking_budget", "thinking", "reasoning", "reasoning_effort"} {
		require.NotContains(t, body, field)
	}
	requireInherited(t, warnings, "WithModel")
	requireInherited(t, warnings, "WithReasoning")
	require.Equal(t, "4096 tokens", warnings["WithReasoning"].Asked)
	require.Empty(t, warnings["WithReasoning"].Sent)
}

func TestAClaudeEffortWithAForcedToolOnlyInheritsTheManualThinkingConflict(t *testing.T) {
	t.Parallel()

	const gateway = "http://litellm.internal/v1"
	forced := llms.WithToolChoice("required")
	body, warnings := hostCall(t, gateway, "anthropic/claude-haiku-5", lookupTool, forced, llms.WithReasoning("low", 0))
	require.Equal(t, "low", body["reasoning_effort"])
	require.NotContains(t, body, "thinking")
	require.Equal(t, "required", body["tool_choice"])
	requireInherited(t, warnings, "WithToolChoice")
	require.Equal(t, "required", warnings["WithToolChoice"].Sent)

	for _, tc := range []struct {
		model  string
		tokens int
	}{
		{"anthropic/claude-haiku-4-5", 0},
		{"anthropic/claude-haiku-5", 2048},
	} {
		body, err := callWithATool(t, gateway, tc.model, forced, llms.WithReasoning("low", tc.tokens))
		var conflict *reasoning.ErrForcedToolUseWithThinking
		require.ErrorAs(t, err, &conflict)
		require.Nil(t, body)
	}
}

func TestAListedReleaseKeepsItsRefusals(t *testing.T) {
	t.Parallel()

	call := func(baseURL, model string, opts ...llms.CallOption) error {
		llm := newUnitLLM(t, WithBaseURL(baseURL), WithModel(model), WithHTTPClient(&bodyDoer{}))
		_, err := llm.GenerateContent(context.Background(),
			[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, opts...)
		return err
	}

	var chatTools *reasoning.ErrChatToolsUnsupported
	require.ErrorAs(t, call("https://api.openai.com/v1", "gpt-6.1-sol", llms.WithExtraBody(map[string]any{
		"tools": []any{map[string]any{"type": "function", "function": map[string]any{"name": "lookup"}}},
	})), &chatTools)
	var stop *reasoning.ErrStopWordsUnsupported
	require.ErrorAs(t, call("https://api.x.ai/v1", "grok-4.7", llms.WithStopWords([]string{"END"})), &stop)
	var budget *reasoning.ErrThinkingBudgetUnsupported
	require.ErrorAs(t, call("http://litellm.internal/v1", "moonshot/kimi-k2.6", llms.WithReasoning("", 4096)), &budget)
	var off *reasoning.ErrReasoningOffUnsupported
	require.ErrorAs(t, call("https://api.x.ai/v1", "grok-4.7", llms.WithReasoningDisabled()), &off)
	require.ErrorAs(t, call("https://api.z.ai/api/paas/v4", "glm-5.3", llms.WithReasoningDisabled()), &off)
	require.ErrorAs(t, call("https://api.minimax.io/v1", "MiniMax-M2.7", llms.WithReasoningDisabled()), &off)
}

func TestXAIRefusesStopForEveryVersionOfAReasoningGrok(t *testing.T) {
	t.Parallel()

	for _, route := range []struct{ baseURL, model string }{
		{"https://api.x.ai/v1", "grok-4.7"}, {"https://api.x.ai/v1", "grok-4.8"}, {"https://api.x.ai/v1", "grok-5"},
		{"http://litellm.internal:4000/v1", "xai/grok-4.8"},
	} {
		model := route.model
		doer := &bodyDoer{}
		llm := newUnitLLM(t, WithBaseURL(route.baseURL), WithModel(model), WithHTTPClient(doer))
		_, err := llm.GenerateContent(context.Background(),
			[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, llms.WithStopWords([]string{"END"}))

		var stop *reasoning.ErrStopWordsUnsupported
		require.ErrorAs(t, err, &stop, model)
		require.Nil(t, doer.body, "%s: the refusal comes before the request", model)
	}
}

func TestAHostThatRejectsAForcedToolWhileThinkingRefusesItForEveryVersion(t *testing.T) {
	t.Parallel()

	tools := lookupTool
	for _, route := range []struct{ baseURL, model string }{
		{"https://api.deepseek.com", "deepseek-v5"},
		{"https://api.deepseek.com", "deepseek-v5-flash"},
		{"https://api.deepseek.com", "deepseek-v4.2-flash"},
		{"http://litellm.example/v1", "deepseek/deepseek-v5-flash"},
		{"https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "qwen3.9-max"},
	} {
		doer := &bodyDoer{}
		llm := newUnitLLM(t, WithBaseURL(route.baseURL), WithModel(route.model), WithHTTPClient(doer))
		_, err := llm.GenerateContent(context.Background(),
			[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
			tools, llms.WithReasoning(llms.ReasoningHigh, 0),
			llms.WithToolChoice(map[string]any{"type": "function", "name": "lookup"}))
		var refusal *reasoning.ErrForcedToolChoiceUnsupported
		require.ErrorAs(t, err, &refusal, route.model)
		require.Nil(t, doer.body, "%s: the request must not be sent", route.model)
	}
}

func TestAModelThatKeepsThinkingIsSentNoSampling(t *testing.T) {
	t.Parallel()

	sampling := []llms.CallOption{llms.WithReasoningDisabled(), llms.WithTemperature(0.7), llms.WithTopP(0.9)}
	body, warnings := hostCall(t, "https://api.openai.com/v1", "gpt-6.4-astra", sampling...)
	assert.NotContains(t, body, "temperature", "its line documents no way to switch thinking off")
	assert.NotContains(t, body, "top_p")
	assert.Equal(t, llms.WarningDrop, warnings["WithTemperature"].Kind)

	body, _ = hostCall(t, "https://api.openai.com/v1", "gpt-6.2-luna", sampling...)
	assert.Equal(t, "none", body["reasoning_effort"])
	assert.InDelta(t, 0.7, body["temperature"], 0)
}
