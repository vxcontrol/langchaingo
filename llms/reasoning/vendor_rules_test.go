package reasoning

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestVendorRulesReachTheModelsAndHostsTheyAreWrittenFor(t *testing.T) {
	t.Parallel()

	const gateway = "litellm.internal"
	for name, holds := range map[string]bool{
		"Grok refuses the penalties":                     RejectsPenalties("grok-4.6"),
		"o4-mini takes no stop words":                    RejectsStop("o4-mini"),
		"GLM on Z.ai is Z.ai's":                          ServedByZAI("glm-5.4", "api.z.ai"),
		"another vendor's name on Z.ai is not":           !ServedByZAI("gpt-4o", "api.z.ai"),
		"MiniMax takes no top_k on its API":              TakesNoTopK("MiniMax-M3", "api.minimax.io"),
		"MiniMax's rule stays on its API":                !TakesNoTopK("MiniMax-M3", gateway),
		"Qwen gets every turn's reasoning back":          ReplaysReasoningOnEveryTurn("qwen3.7-plus"),
		"LiteLLM's azure route calls the responses API":  MovesToolsToResponses("azure/gpt-5.6-sol", gateway),
		"a codex whose efforts are unknown may sample":   !RejectsSamplingWhileThinking("gpt-5.3-codex"),
		"Claude takes no json_object":                    TakesNoJSONObject("anthropic/claude-sonnet-5"),
		"a Claude nobody listed thinks adaptively asked": ResolveMechanism("anthropic.claude-foo", true, true, true) == MechanismAdaptive,
		"GLM 5.4 thinks whatever Ollama is asked":        ResolveOff("glm-5.4", ProviderOllama) != ResolveOff("glm-5.2", ProviderOllama),
	} {
		assert.True(t, holds, name)
	}

	for name, holds := range map[string]bool{
		"a word that starts with pro is no Pro model":    !ChatCompletionsUnsupported("gpt-5.4-prometheus"),
		"GPT-5.6 takes prompt cache options":             TakesPromptCacheOptions("gpt-5.6-terra"),
		"open Qwen3 thinks only in a stream":             DashScopeThinkingRequiresStream("dashscope/qwen3-8b", gateway),
		"LiteLLM's dashscope route is not QwenCloud":     !DashScopeStreamsOnly("dashscope/qwen3.8-2.4t-a95b", gateway),
		"Qwen reads enable_thinking":                     DashScopeTakesEnableThinking("dashscope/qwen3-8b"),
		"MiniMax at Alibaba does not":                    !DashScopeTakesEnableThinking("dashscope/MiniMax-M3"),
		"Kimi K2.5 at Alibaba thinks when the flag asks": DashScopeGuestThinkingEnabledByFlag("dashscope/kimi-k2.5"),
		"GLM 4.5 at Alibaba takes a budget":              DashScopeTakesThinkingBudget("dashscope/glm-4.5"),
		"GLM 5.3 at Alibaba takes no top_k":              DashScopeTakesNoTopK("dashscope/glm-5.3"),
		"Kimi at Alibaba takes no repetition penalty":    DashScopeTakesNoRepetitionPenalty("dashscope/kimi-k3"),
		"Gemini 3.6 takes no prefill":                    GeminiRejectsAssistantPrefill("gemini-3.6-flash"),
		"Gemini 3 takes no penalties":                    GeminiTakesNoCandidatesOrPenalties("gemini-3.5-flash"),
		"Gemini 3 image models take no budget":           GeminiTakesNoThinkingBudget("gemini-3.1-flash-image", false),
		"Gemini 3.8 Flash Cyber calls no functions":      GeminiServesNoFunctionCalling("gemini-3.8-flash-cyber"),
		"Claude 4.5 on Bedrock caches for an hour":       !BedrockCachesFiveMinutesOnly("us.anthropic.claude-opus-4-5-20251101-v1:0"),
		"GLM 5 on Bedrock does not think":                IsBedrockNonReasoningModel("zai.glm-5"),
		"gpt-oss on Bedrock takes a schema":              BedrockSupportsStructuredOutput("openai.gpt-oss-120b"),
	} {
		assert.True(t, holds, name)
	}

	takes, shares := DashScopeThinkingBudget("qwen4-max", "dashscope-intl.aliyuncs.com")
	assert.Equal(t, []bool{true, true}, []bool{takes, shares}, "the budget of Qwen4 counts against its answer")
	takes, _ = DashScopeThinkingBudget("deepseek-v4-pro-0813", "maas.qwencloudapi.com")
	assert.True(t, takes)
	minimum, _, _ := GeminiBudgetRange("gemini-2.5-pro")
	assert.Equal(t, 128, minimum)
	assert.Equal(t, "max", DashScopeGuestEffort("dashscope/kimi/kimi-k3", "high"))
	assert.Equal(t, "low", ReportedCaps([]string{"none", "low", "high"}).ClampEffort("minimal"))
	assert.InDelta(t, NovaMinSampling, NovaClampTemperature("us.amazon.nova-2-lite-v1:0", 0), 0)
	assert.Equal(t, []string{"frequency_penalty", "presence_penalty", "seed"}, RefusedChatFields("glm-5.2", "api.z.ai"))
	assert.InDelta(t, 0.6, FixedTemperature("kimi-k2.6", false), 0)
	assert.InDelta(t, 1, FixedTemperature("kimi-k2.6", true), 0)
}

func TestARefusalNamesTheModelAndWhatItRefused(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		refusal error
		says    []string
	}{
		{&ErrAssistantPrefillUnsupported{Model: "claude-opus-4-6"}, []string{"claude-opus-4-6"}},
		{&ErrForcedToolUseWithThinking{Model: "claude-haiku-4-5"}, []string{"claude-haiku-4-5", "thinking"}},
		{&ErrForcedToolChoiceUnsupported{Model: "claude-opus-5-5", Choice: "any"}, []string{"claude-opus-5-5", `"any"`}},
		{&ErrEffortHasNoBudget{Model: "claude-haiku-4-5", Effort: "minimal"}, []string{"claude-haiku-4-5", "minimal"}},
	} {
		for _, part := range tc.says {
			assert.ErrorContains(t, tc.refusal, part)
		}
	}
}

func TestThinkingThatCameAfterACallStaysBehindItWhenTheTextGoesFirst(t *testing.T) {
	t.Parallel()

	first, after := Block{Text: "before"}, Block{Text: "after the call", AfterToolCalls: 1}
	place := Place([]Block{first, after})

	assert.Equal(t, []Block{first}, place.BeforeText())
	assert.Empty(t, place.BeforeToolCall())
	assert.Equal(t, []Block{after}, place.Rest())
}

func TestQwenCloudListsItsOwnGuestsForJSONMode(t *testing.T) {
	t.Parallel()

	for model, refused := range map[string]bool{"glm-4.7": true, "kimi-k2-thinking": true, "glm-5.1": false} {
		assert.False(t, DashScopeTakesNoJSONObject(model, "dashscope-intl.aliyuncs.com"), model)
		assert.Equal(t, refused, DashScopeTakesNoJSONObject(model, "maas.qwencloudapi.com"), model)
	}
}

func TestTheThinkingAClaudeReportsNamesItsKind(t *testing.T) {
	t.Parallel()

	for kind, report := range map[ClaudeReasoningKind]ClaudeReport{
		ClaudeReasoningAdaptiveAndBudget: {Adaptive: true, Budget: true},
		ClaudeReasoningAdaptiveOnly:      {Adaptive: true},
		ClaudeReasoningBudgetOnly:        {Budget: true},
		ClaudeReasoningUnknown:           {},
	} {
		assert.Equal(t, kind, report.Kind())
	}
}
