package openai

import (
	"maps"
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

func TestAFieldTheVendorRefusesStaysOffTheWireAndIsReported(t *testing.T) {
	t.Parallel()

	knobs := map[string]struct {
		option string
		set    llms.CallOption
		sent   any
	}{
		"temperature":        {"WithTemperature", llms.WithTemperature(0.5), 0.5},
		"top_p":              {"WithTopP", llms.WithTopP(0.9), 0.9},
		"top_k":              {"WithTopK", llms.WithTopK(40), float64(40)},
		"min_p":              {"WithMinP", llms.WithMinP(0.05), 0.05},
		"repetition_penalty": {"WithRepetitionPenalty", llms.WithRepetitionPenalty(1.05), 1.05},
		"frequency_penalty":  {"WithFrequencyPenalty", llms.WithFrequencyPenalty(0.1), 0.1},
		"presence_penalty":   {"WithPresencePenalty", llms.WithPresencePenalty(0.2), 0.2},
		"logprobs":           {"WithLogProbs", llms.WithLogProbs(true), true},
	}
	mistrals := []string{"logprobs", "min_p", "repetition_penalty", "top_k"}
	for _, tc := range []struct {
		baseURL, model string
		refused        []string
	}{
		{mistralHostURL, "mistral-small-latest", mistrals},
		{mistralHostURL, "mistral-large-latest", mistrals},
		{gatewayBaseURL, "mistral/mistral-medium-latest", mistrals},
		{mistralHostURL, "zai-glm-5-4", []string{"min_p", "repetition_penalty"}},
		{mistralHostURL, "mistral-5-flash", []string{
			"frequency_penalty", "logprobs", "min_p", "presence_penalty", "repetition_penalty", "temperature", "top_k", "top_p",
		}},
		{zaiBaseURL, "glm-5.3", []string{"frequency_penalty", "presence_penalty"}},
		{gatewayBaseURL, "zai/glm-5.2", []string{"frequency_penalty", "presence_penalty"}},
		{modelStudioBaseURL, "kimi-k2.6", []string{"repetition_penalty", "top_k"}},
		{"http://vllm.internal:8000/v1", "mistralai/Mistral-Small-4", nil},
	} {
		for _, field := range slices.Sorted(maps.Keys(knobs)) {
			body, warnings := hostCall(t, tc.baseURL, tc.model, knobs[field].set)
			if slices.Contains(tc.refused, field) {
				assert.NotContains(t, body, field, tc.model)
				assert.Equal(t, llms.WarningDrop, warnings[knobs[field].option].Kind, "%s on %s", field, tc.model)
				continue
			}
			assert.Equal(t, knobs[field].sent, body[field], "%s on %s", field, tc.model)
			assert.NotContains(t, warnings, knobs[field].option, "%s on %s", field, tc.model)
		}
	}
}

func TestAZeroTemperatureTheVendorRefusesIsReported(t *testing.T) {
	t.Parallel()

	body, warnings := hostCall(t, mistralHostURL, "mistral-5-flash", llms.WithTemperature(0), llms.WithFrequencyPenalty(0))
	assert.NotContains(t, body, "temperature")
	assert.Equal(t, "0", warnings["WithTemperature"].Asked)
	assert.NotContains(t, warnings, "WithFrequencyPenalty")
}

func TestAValueTheModelRunsAtAnywayIsDroppedSilently(t *testing.T) {
	t.Parallel()

	const moonshot = "https://api.moonshot.ai/v1"
	for _, tc := range []struct {
		baseURL, model    string
		temperature, topP float64
		lost              []string
	}{
		{moonshot, "kimi-k3.1-pro", 1, 0.95, nil},
		{moonshot, "kimi-k3.1-pro", 0.7, 0.9, []string{"WithTemperature", "WithTopP"}},
		{moonshot, "kimi-k3.1-pro", 1, 1, []string{"WithTopP"}},
		{"https://api.openai.com/v1", "gpt-6-luna", 1, 1, nil},
		{"https://api.openai.com/v1", "gpt-6-luna", 0.5, 1, []string{"WithTemperature"}},
		{mistralHostURL, "mistral-5-flash", 1, 1, nil},
		{"http://litellm.internal:4000/v1", "anthropic/claude-sonnet-5", 1, 0.99, nil},
		{"http://litellm.internal:4000/v1", "anthropic/claude-sonnet-5", 1, 1, []string{"WithTopP"}},
	} {
		body, warnings := hostCall(t, tc.baseURL, tc.model, llms.WithTemperature(tc.temperature), llms.WithTopP(tc.topP))
		assert.NotContains(t, body, "temperature", tc.model)
		assert.NotContains(t, body, "top_p", tc.model)
		assert.ElementsMatch(t, tc.lost, slices.Collect(maps.Keys(warnings)), "%s at %v and %v", tc.model, tc.temperature, tc.topP)
	}
}

func TestTheSeedTravelsUnderTheNameTheVendorGivesIt(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct{ baseURL, model, field string }{
		{mistralHostURL, "mistral-small-latest", "random_seed"},
		{gatewayBaseURL, "mistral/mistral-small-latest", "random_seed"},
		{mistralHostURL, "zai-glm-5-4", "random_seed"},
		{modelStudioBaseURL, "qwen3.8-max", "seed"},
		{"https://api.openai.com/v1", "gpt-5.4-mini", "seed"},
	} {
		body, warnings := hostCall(t, tc.baseURL, tc.model, llms.WithSeed(7))
		assert.Equal(t, float64(7), body[tc.field], tc.model)
		assert.NotContains(t, warnings, "WithSeed", tc.model)
		if tc.field != "seed" {
			assert.NotContains(t, body, "seed", tc.model)
		}
	}
	body, warnings := hostCall(t, zaiBaseURL, "glm-5.3", llms.WithSeed(7))
	assert.NotContains(t, body, "seed")
	assert.Equal(t, "7", warnings["WithSeed"].Asked)
}

func TestModelStudioTakesNoMaxOnQwen36Flash(t *testing.T) {
	t.Parallel()

	body, warnings := hostCall(t, modelStudioBaseURL, "qwen3.6-flash", llms.WithReasoning(llms.ReasoningMax, 0))
	assert.Equal(t, "xhigh", body["reasoning_effort"])
	assert.Equal(t, llms.WarningClamp, warnings["WithReasoning"].Kind)

	body, _ = hostCall(t, modelStudioBaseURL, "qwen3.8-flash", llms.WithReasoning(llms.ReasoningMax, 0))
	assert.Equal(t, "max", body["reasoning_effort"])
}

func TestAGeminiThatCannotStopThinkingRefusesOffOnThisDoorToo(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"google/gemini-4-carbon", "google/gemini-3.8-flash", "google/gemini-3.1-pro-preview"} {
		body, _, err := callRecording(t, "https://openrouter.ai/api/v1", model, llms.WithReasoningDisabled())
		var refusal *reasoning.ErrReasoningOffUnsupported
		require.ErrorAs(t, err, &refusal, model)
		assert.Nil(t, body, model)
	}
	for _, model := range []string{"google/gemini-3.1-flash-lite", "google/gemini-3-flash-preview"} {
		body, warnings := hostCall(t, "https://openrouter.ai/api/v1", model, llms.WithReasoningDisabled())
		assert.Equal(t, "none", body["reasoning_effort"], model)
		assert.Empty(t, warnings, "%s stops thinking on OpenRouter", model)
	}
}
