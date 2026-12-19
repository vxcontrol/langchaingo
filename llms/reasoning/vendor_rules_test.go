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
