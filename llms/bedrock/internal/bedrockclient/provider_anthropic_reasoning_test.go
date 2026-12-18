package bedrockclient

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/vxcontrol/langchaingo/llms"
)

func marshalAnthropicInput(t *testing.T, input anthropicTextGenerationInput) map[string]any {
	t.Helper()
	raw, err := json.Marshal(input)
	require.NoError(t, err)
	var fields map[string]any
	require.NoError(t, json.Unmarshal(raw, &fields))
	return fields
}

func TestApplyAnthropicReasoning_SendsTheTopEffortsBedrockServes(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		model  string
		effort llms.ReasoningEffort
		sent   string
	}{
		{"us.anthropic.claude-opus-5-5", llms.ReasoningXHigh, "xhigh"},
		{"us.anthropic.claude-opus-5-5", llms.ReasoningMax, "max"},
		{"us.anthropic.claude-fable-5-1", llms.ReasoningXHigh, "xhigh"},
		{"us.anthropic.claude-haiku-5-5", llms.ReasoningXHigh, "xhigh"},
		{"us.anthropic.claude-haiku-5-5", llms.ReasoningMax, "max"},
	} {
		input := anthropicTextGenerationInput{MaxTokens: 2048}
		require.NoError(t, applyAnthropicReasoning(&input,
			&llms.ReasoningConfig{Effort: tc.effort, Adaptive: true}, tc.model, 2048, nil))

		outputConfig, _ := marshalAnthropicInput(t, input)["output_config"].(map[string]any)
		assert.Equal(t, tc.sent, outputConfig["effort"], "%s at %s", tc.model, tc.effort)
	}
}

func TestApplyAnthropicReasoning_Adaptive(t *testing.T) {
	t.Parallel()

	input := anthropicTextGenerationInput{
		MaxTokens:   2048,
		Temperature: ptr(0.8),
		TopP:        0.9,
		TopK:        40,
	}
	require.NoError(t, applyAnthropicReasoning(&input,
		&llms.ReasoningConfig{Effort: llms.ReasoningXHigh, Adaptive: true},
		"anthropic.claude-opus-4-7-v1:0", 2048, nil))

	fields := marshalAnthropicInput(t, input)

	thinking, _ := fields["thinking"].(map[string]any)
	assert.Equal(t, "adaptive", thinking["type"])
	assert.Equal(t, "summarized", thinking["display"])
	_, hasBudget := thinking["budget_tokens"]
	assert.False(t, hasBudget, "adaptive thinking must not carry a token budget")

	outputConfig, _ := fields["output_config"].(map[string]any)
	assert.Equal(t, "xhigh", outputConfig["effort"], "Bedrock serves xhigh on Opus 4.7")

	for _, key := range []string{"temperature", "top_p", "top_k"} {
		_, has := fields[key]
		assert.False(t, has, "adaptive must omit %s", key)
	}
}

func TestApplyAnthropicReasoning_AdaptiveBypassesVersionGate(t *testing.T) {
	t.Parallel()

	// A model family newer than the budget allowlist knows must still carry adaptive.
	input := anthropicTextGenerationInput{MaxTokens: 2048}
	require.NoError(t, applyAnthropicReasoning(&input,
		&llms.ReasoningConfig{Effort: llms.ReasoningHigh, Adaptive: true},
		"us.anthropic.claude-sonnet-5-v1:0", 2048, nil))

	require.NotNil(t, input.Thinking)
	assert.Equal(t, "adaptive", input.Thinking.Type)
	require.NotNil(t, input.OutputConfig)
	assert.Equal(t, "high", input.OutputConfig.Effort)
}

func TestApplyAnthropicReasoning_AdaptiveOnPreAdaptiveModelIsGated(t *testing.T) {
	t.Parallel()

	// claude-3-5-haiku has no adaptive (indeed no extended thinking): an adaptive
	// request must not be forwarded as thinking.type=adaptive, which would 400.
	input := anthropicTextGenerationInput{MaxTokens: 2048}
	require.NoError(t, applyAnthropicReasoning(&input,
		&llms.ReasoningConfig{Effort: llms.ReasoningHigh, Adaptive: true},
		"us.anthropic.claude-3-5-haiku-20241022-v1:0", 2048, nil))

	assert.Nil(t, input.Thinking, "pre-adaptive model must not receive adaptive thinking")
}

func TestApplyAnthropicReasoning_AdaptiveWithoutAnEffortLeavesTheDepthToTheVendor(t *testing.T) {
	t.Parallel()

	input := anthropicTextGenerationInput{MaxTokens: 2048}
	require.NoError(t, applyAnthropicReasoning(&input,
		&llms.ReasoningConfig{Adaptive: true},
		"anthropic.claude-opus-4-7-v1:0", 2048, nil))

	require.NotNil(t, input.Thinking)
	assert.Equal(t, "adaptive", input.Thinking.Type)
	assert.Nil(t, input.OutputConfig)
}

func TestApplyAnthropicReasoning_NoBudgetEffortForOpus45OnBedrock(t *testing.T) {
	t.Parallel()

	input := anthropicTextGenerationInput{MaxTokens: 8000}
	require.NoError(t, applyAnthropicReasoning(&input,
		&llms.ReasoningConfig{Mode: llms.ReasoningOn, Effort: llms.ReasoningHigh},
		"us.anthropic.claude-opus-4-5-20251101-v1:0", 8000, nil))

	fields := marshalAnthropicInput(t, input)

	thinking, _ := fields["thinking"].(map[string]any)
	assert.Equal(t, "enabled", thinking["type"], "Opus 4.5 is budget-only")

	_, hasOutputConfig := fields["output_config"]
	assert.False(t, hasOutputConfig, "Bedrock rejects output_config.effort on Opus 4.5")
}

func TestApplyAnthropicReasoning_Budget(t *testing.T) {
	t.Parallel()

	input := anthropicTextGenerationInput{
		MaxTokens:   8000,
		Temperature: ptr(0.8),
		TopP:        0.9,
		TopK:        40,
	}
	require.NoError(t, applyAnthropicReasoning(&input,
		&llms.ReasoningConfig{Effort: llms.ReasoningMedium},
		"anthropic.claude-opus-4-6-v1:0", 8000, nil))

	fields := marshalAnthropicInput(t, input)

	thinking, _ := fields["thinking"].(map[string]any)
	assert.Equal(t, "enabled", thinking["type"])
	assert.EqualValues(t, 2666, thinking["budget_tokens"]) // medium => max(8000/3, 2048)
	_, hasDisplay := thinking["display"]
	assert.False(t, hasDisplay, "budget thinking has no display field")

	outputConfig, _ := fields["output_config"].(map[string]any)
	assert.Equal(t, "medium", outputConfig["effort"],
		"Opus 4.6 accepts an effort alongside its budget")

	assert.EqualValues(t, 1.0, fields["temperature"])
	_, hasTopP := fields["top_p"]
	assert.False(t, hasTopP, "budget thinking drops top_p")
	_, hasTopK := fields["top_k"]
	assert.False(t, hasTopK, "budget thinking drops top_k")
}

func TestApplyAnthropicReasoning_BudgetKeepsVersionGate(t *testing.T) {
	t.Parallel()

	input := anthropicTextGenerationInput{MaxTokens: 2048}
	require.NoError(t, applyAnthropicReasoning(&input,
		&llms.ReasoningConfig{Effort: llms.ReasoningMedium},
		"anthropic.claude-v2", 2048, nil))

	assert.Nil(t, input.Thinking, "budget thinking stays gated to the reasoning allowlist")
}

func TestApplyAnthropicReasoning_NilConfig(t *testing.T) {
	t.Parallel()

	// Budget-capable model: nil config is a no-op, sampling untouched.
	input := anthropicTextGenerationInput{MaxTokens: 2048, Temperature: ptr(0.8)}
	require.NoError(t, applyAnthropicReasoning(&input, nil, "us.anthropic.claude-sonnet-4-5-20250929-v1:0", 2048, nil))

	assert.Nil(t, input.Thinking)
	assert.Nil(t, input.OutputConfig)
	assert.Equal(t, ptr(0.8), input.Temperature)
}

func TestApplyAnthropicReasoning_AdaptiveOnlyDropsSamplingWithoutConfig(t *testing.T) {
	t.Parallel()

	// Adaptive-only model rejects sampling params even with no reasoning config.
	input := anthropicTextGenerationInput{MaxTokens: 2048, Temperature: ptr(0.8), TopP: 0.9, TopK: 40}
	require.NoError(t, applyAnthropicReasoning(&input, nil, "anthropic.claude-opus-4-7-v1:0", 2048, nil))

	assert.Nil(t, input.Thinking)
	assert.Nil(t, input.Temperature)
	assert.EqualValues(t, 0, input.TopP)
	assert.EqualValues(t, 0, input.TopK)
}

func TestApplyAnthropicReasoning_BudgetOnAdaptiveOnlyUpgrades(t *testing.T) {
	t.Parallel()

	// Budget request on an adaptive-only model must become adaptive, not 400.
	input := anthropicTextGenerationInput{MaxTokens: 4096}
	require.NoError(t, applyAnthropicReasoning(&input,
		&llms.ReasoningConfig{Effort: llms.ReasoningMedium}, // budget preference
		"anthropic.claude-opus-4-8-v1:0", 4096, nil))

	require.NotNil(t, input.Thinking)
	assert.Equal(t, "adaptive", input.Thinking.Type)
	require.NotNil(t, input.OutputConfig)
}

func TestApplyAnthropicReasoning_AdaptiveOnBudgetOnlyDowngrades(t *testing.T) {
	t.Parallel()

	// Adaptive request on a budget-only model must become budget, not 400.
	input := anthropicTextGenerationInput{MaxTokens: 4096}
	require.NoError(t, applyAnthropicReasoning(&input,
		&llms.ReasoningConfig{Effort: llms.ReasoningHigh, Adaptive: true},
		"us.anthropic.claude-haiku-4-5-20251001-v1:0", 4096, nil))

	require.NotNil(t, input.Thinking)
	assert.Equal(t, "enabled", input.Thinking.Type)
	assert.Nil(t, input.OutputConfig)
}

func TestApplyAnthropicReasoning_OffDefaultOnSendsDisabled(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"us.anthropic.claude-sonnet-5-v1:0", "us.anthropic.claude-opus-5-v1:0"} {
		t.Run(model, func(t *testing.T) {
			t.Parallel()

			input := anthropicTextGenerationInput{MaxTokens: 2048}
			err := applyAnthropicReasoning(&input,
				&llms.ReasoningConfig{Mode: llms.ReasoningOff, Effort: llms.ReasoningXHigh}, model, 2048, nil)
			require.NoError(t, err)

			fields := marshalAnthropicInput(t, input)
			assert.Equal(t, map[string]any{"type": "disabled"}, fields["thinking"])
			assert.NotContains(t, fields, "output_config", "Opus 5 rejects xhigh and max next to disabled thinking")
		})
	}
}

func TestApplyAnthropicReasoning_OffDefaultOffOmits(t *testing.T) {
	t.Parallel()

	// Opus 4.8 does not think by default, so off omits the field (omit == off).
	input := anthropicTextGenerationInput{MaxTokens: 2048}
	err := applyAnthropicReasoning(&input,
		&llms.ReasoningConfig{Mode: llms.ReasoningOff},
		"anthropic.claude-opus-4-8-v1:0", 2048, nil)

	require.NoError(t, err)
	assert.Nil(t, input.Thinking, "off on a default-off model omits thinking")
}

func TestApplyAnthropicReasoning_OffAlwaysOnSendsNoThinking(t *testing.T) {
	t.Parallel()

	input := anthropicTextGenerationInput{MaxTokens: 2048}
	err := applyAnthropicReasoning(&input,
		&llms.ReasoningConfig{Mode: llms.ReasoningOff},
		"us.anthropic.claude-fable-5-v1:0", 2048, nil)

	require.NoError(t, err)
	assert.Nil(t, input.Thinking,
		"the refusal belongs to the door, which turns the call away before this payload is built")
}

func TestApplyAnthropicReasoning_DropsTopPWhenBothSamplingParamsSet(t *testing.T) {
	t.Parallel()

	for _, model := range []string{
		"us.anthropic.claude-haiku-4-5-20251001-v1:0",
		"us.anthropic.claude-sonnet-4-5-20250929-v1:0",
		"us.anthropic.claude-opus-4-5-20251101-v1:0",
		"us.anthropic.claude-sonnet-4-6",
		"us.anthropic.claude-opus-4-6-v1",
	} {
		t.Run(model, func(t *testing.T) {
			input := anthropicTextGenerationInput{MaxTokens: 2048, Temperature: ptr(0.5), TopP: 0.9}
			require.NoError(t, applyAnthropicReasoning(&input, &llms.ReasoningConfig{}, model, 2048, nil))
			fields := marshalAnthropicInput(t, input)
			_, hasTemp := fields["temperature"]
			_, hasTopP := fields["top_p"]
			require.True(t, hasTemp,
				"the model takes a temperature; dropping both params would satisfy a not-both assertion: %v", fields)
			assert.False(t, hasTopP, "top_p is the one that goes: %v", fields)
		})
	}
}

func TestApplyAnthropicReasoning_BudgetKeepsTheSamplingRefusal(t *testing.T) {
	t.Parallel()

	input := anthropicTextGenerationInput{MaxTokens: 4096, Temperature: ptr(0.8), TopP: 0.9, TopK: 40}
	require.NoError(t, applyAnthropicReasoning(&input,
		&llms.ReasoningConfig{Effort: llms.ReasoningMedium, Tokens: 2048},
		"anthropic.claude-mythos-preview-v1:0", 4096, nil))

	fields := marshalAnthropicInput(t, input)

	thinking, _ := fields["thinking"].(map[string]any)
	assert.Equal(t, "enabled", thinking["type"], "budget thinking must reach the wire")
	_, hasTemperature := fields["temperature"]
	assert.False(t, hasTemperature,
		"a model listed as rejecting sampling must not be handed temperature back by the budget path")
}

func TestApplyAnthropicReasoning_BudgetStillPinsWhereSamplingIsAccepted(t *testing.T) {
	t.Parallel()

	input := anthropicTextGenerationInput{MaxTokens: 4096, Temperature: ptr(0.8), TopP: 0.9, TopK: 40}
	require.NoError(t, applyAnthropicReasoning(&input,
		&llms.ReasoningConfig{Effort: llms.ReasoningMedium, Tokens: 2048},
		"anthropic.claude-opus-4-6-v1:0", 4096, nil))

	fields := marshalAnthropicInput(t, input)

	thinking, _ := fields["thinking"].(map[string]any)
	assert.Equal(t, "enabled", thinking["type"])
	assert.InDelta(t, 1.0, fields["temperature"], 0.0001)
}

func TestApplyAnthropicReasoning_UnsetMaxTokensUsesTheSharedDefault(t *testing.T) {
	t.Parallel()

	cfg := &llms.ReasoningConfig{Effort: llms.ReasoningMedium}
	input := anthropicTextGenerationInput{}
	require.NoError(t, applyAnthropicReasoning(&input, cfg, "anthropic.claude-sonnet-4-5-v1:0", 0, nil))

	fields := marshalAnthropicInput(t, input)
	thinking, ok := fields["thinking"].(map[string]any)
	require.True(t, ok, "budget thinking must reach the wire, got %v", fields)

	want := cfg.GetTokens(0)
	assert.InDelta(t, float64(want), thinking["budget_tokens"], 0.5,
		"an unset max-tokens must fall back to the same number every other caller gets")
}

func TestApplyAnthropicReasoning_ReachesTheClaude5Generation(t *testing.T) {
	t.Parallel()

	for _, modelID := range []string{
		"us.anthropic.claude-sonnet-5-v1:0",
		"us.anthropic.claude-opus-5-v1:0",
		"us.anthropic.claude-fable-5-v1:0",
	} {
		t.Run(modelID, func(t *testing.T) {
			t.Parallel()

			input := anthropicTextGenerationInput{MaxTokens: 8000}
			require.NoError(t, applyAnthropicReasoning(&input,
				&llms.ReasoningConfig{Effort: llms.ReasoningMedium},
				modelID, 8000, nil))

			fields := marshalAnthropicInput(t, input)
			thinking, _ := fields["thinking"].(map[string]any)
			require.NotNil(t, thinking, "legacy door asks this model to think")
			assert.Equal(t, "adaptive", thinking["type"])
			assert.Equal(t, "summarized", thinking["display"])

			outputConfig, _ := fields["output_config"].(map[string]any)
			assert.Equal(t, "medium", outputConfig["effort"])
		})
	}
}
