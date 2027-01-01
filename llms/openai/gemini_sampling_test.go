package openai

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

func sendToAGateway(t *testing.T, model string, options ...llms.CallOption) (map[string]any, []llms.Warning) {
	t.Helper()

	var body map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.NoError(t, json.NewDecoder(r.Body).Decode(&body))
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
	}))
	t.Cleanup(server.Close)
	gateway, err := New(WithBaseURL(server.URL), WithToken("test"), WithModel(model))
	require.NoError(t, err)

	resp, err := gateway.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, options...)

	require.NoError(t, err)
	return body, resp.Warnings
}

func dropped(warnings []llms.Warning) []string {
	var lost []string
	for _, w := range warnings {
		if w.Kind == llms.WarningDrop {
			lost = append(lost, w.Option+" "+w.Asked)
		}
	}
	return lost
}

func TestAGeminiWhoseSamplingGoogleDeprecatedIsAskedWithoutIt(t *testing.T) {
	t.Parallel()

	for model, ignores := range map[string]bool{
		"gemini/gemini-3.5-flash-lite": true, "gemini/gemini-3.6-flash": true, "vertex_ai/gemini-3.8-flash": true,
		"gemini-3.8-flash": true, "google/gemini-3.7-flash": true, "gemini/gemini-4-hydrogen": true, "gemini/gemini-helium": true,
		"gemini/gemini-flash-latest": true, "gemini/gemini-5-flash": true,
		"vertex_ai/gemini-3.5-flash": false, "vertex_ai/gemini-3.5-flash-lite": true, "gemini/gemini-3.5-flash": true,
		"gemini/gemini-3.1-flash-lite": false, "gemini/gemini-3-flash-preview": false, "gemini/gemini-2.5-flash": false, "gemini/gemma-4-31b-it": false,
	} {
		t.Run(model, func(t *testing.T) {
			t.Parallel()

			body, warnings := sendToAGateway(t, model, llms.WithTemperature(0.7), llms.WithTopP(0.9), llms.WithTopK(40))
			if !ignores {
				assert.Subset(t, body, map[string]any{"temperature": 0.7, "top_p": 0.9, "top_k": 40.0})
				assert.Empty(t, warnings)
				return
			}
			for _, field := range []string{"temperature", "top_p", "top_k"} {
				assert.NotContains(t, body, field)
			}
			assert.Equal(t, []string{"WithTemperature 0.7", "WithTopP 0.9", "WithTopK 40"}, dropped(warnings))
			for _, w := range warnings {
				if w.Kind == llms.WarningDrop {
					assert.Contains(t, w.Reason, "ignores sampling")
				}
			}

			body, warnings = sendToAGateway(t, model, llms.WithTemperature(1), llms.WithTopP(0.95))
			assert.NotContains(t, body, "temperature")
			assert.Empty(t, dropped(warnings), "the model runs at these values, so the caller loses nothing")
		})
	}
}

func TestGemini35FlashKeepsItsSamplingOnTheAddressesOfVertexAI(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		host, model string
		keeps       bool
	}{
		{"aiplatform.googleapis.com", "google/gemini-3.5-flash", true},
		{"us-central1-aiplatform.googleapis.com", "google/gemini-3.5-flash", true},
		{"aiplatform.us.rep.googleapis.com", "google/gemini-3.5-flash", true},
		{"aiplatform.googleapis.com", "google/gemini-3.5-flash-lite", false},
		{"generativelanguage.googleapis.com", "gemini-3.5-flash", false},
	} {
		doer := &bodyDoer{}
		resp, err := newUnitLLM(t, WithBaseURL("https://"+tc.host+"/v1"), WithModel(tc.model), WithHTTPClient(doer)).
			GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
				llms.WithTemperature(0.7), llms.WithTopP(0.9))
		require.NoError(t, err)

		var body map[string]any
		require.NoError(t, json.Unmarshal(doer.body, &body))
		assert.Equal(t, tc.keeps, body["temperature"] == 0.7 && body["top_p"] == 0.9, "%s on %s", tc.model, tc.host)
		assert.Equal(t, tc.keeps, len(dropped(resp.Warnings)) == 0, "%s on %s", tc.model, tc.host)

		hint := llms.ReasoningSupportFor(reasoning.RouteOn(tc.model, tc.host), reasoning.ProviderOpenAI)
		assert.Equal(t, tc.keeps, !hint.RejectsSampling, "%s on %s", tc.model, tc.host)
	}
}

func TestAGeminiBehindAGatewayTakesNoPenaltiesAndOneCandidate(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		model             string
		penalties, choice bool
	}{
		{"gemini/gemini-3.1-flash-lite", false, false},
		{"gemini/gemini-2.5-flash-lite", false, true},
		{"vertex_ai/gemini-2.5-flash-lite", true, true},
		{"gemini-2.5-flash-lite", true, true},
		{"vertex_ai/gemini-3.6-flash", false, false},
	} {
		t.Run(tc.model, func(t *testing.T) {
			t.Parallel()

			body, warnings := sendToAGateway(t, tc.model, llms.WithFrequencyPenalty(0.1), llms.WithPresencePenalty(0.2), llms.WithN(2))

			var want []string
			if !tc.penalties {
				want = append(want, "WithFrequencyPenalty 0.1", "WithPresencePenalty 0.2")
			}
			if !tc.choice {
				want = append(want, "WithN 2")
			}
			assert.ElementsMatch(t, want, dropped(warnings))
			assert.Equal(t, tc.penalties, body["frequency_penalty"] == 0.1 && body["presence_penalty"] == 0.2)
			assert.Equal(t, tc.choice, body["n"] == 2.0)
		})
	}
}

func TestGoogleTakesNoPenaltiesAtItsOwnOpenAIAddress(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3.1-flash-lite"} {
		body, warnings := hostCall(t, "https://generativelanguage.googleapis.com/v1beta/openai", model,
			llms.WithFrequencyPenalty(0.1), llms.WithPresencePenalty(0.2))
		for _, field := range []string{"frequency_penalty", "presence_penalty"} {
			assert.NotContains(t, body, field, model)
		}
		assert.Equal(t, "0.1", warnings["WithFrequencyPenalty"].Asked, model)
		assert.Equal(t, "0.2", warnings["WithPresencePenalty"].Asked, model)
	}
}

func TestGoogleIsSentOnlyTheFieldsItsOpenAIAddressKnows(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"gemini-2.5-flash", "gemini-3.1-flash-lite", "gemma-4-31b-it"} {
		body, warnings := hostCall(t, "https://generativelanguage.googleapis.com/v1beta/openai", model,
			llms.WithTemperature(0.3), llms.WithTopP(0.8), llms.WithSeed(7), llms.WithTopK(20), llms.WithMinP(0.1),
			llms.WithRepetitionPenalty(1.1), llms.WithFrequencyPenalty(0.1), llms.WithLogProbs(true))
		for option, field := range map[string]string{
			"WithSeed": "seed", "WithTopK": "top_k", "WithMinP": "min_p", "WithLogProbs": "logprobs",
			"WithRepetitionPenalty": "repetition_penalty", "WithFrequencyPenalty": "frequency_penalty",
		} {
			assert.NotContains(t, body, field, model)
			assert.Equal(t, llms.WarningDrop, warnings[option].Kind, "%s: %s", model, option)
		}
		assert.Equal(t, 0.3, body["temperature"], model)
		assert.Equal(t, 0.8, body["top_p"], model)
	}
}

func TestAnOffThatLeavesAGeminiThinkingIsReported(t *testing.T) {
	t.Parallel()

	for model, stillThinks := range map[string]bool{
		"gemini/gemini-3.5-flash-lite": true, "gemini/gemini-3.6-flash": true, "gemini/gemini-3.8-flash": true,
		"gemini/gemini-4-hydrogen": true, "gemini/gemini-2.5-pro": true,
		"gemini/gemini-2.5-flash": false, "gemini/gemini-2.5-flash-lite": false,
	} {
		t.Run(model, func(t *testing.T) {
			t.Parallel()

			body, warnings := sendToAGateway(t, model, llms.WithReasoningDisabled())

			assert.Equal(t, "none", body["reasoning_effort"])
			if !stillThinks {
				assert.Empty(t, warnings)
				return
			}
			require.Len(t, warnings, 1)
			assert.Equal(t, "WithReasoningDisabled", warnings[0].Option)
			assert.Equal(t, "none", warnings[0].Sent)
		})
	}
}

func TestAGeminiIsAskedForNoLevelGoogleLacks(t *testing.T) {
	t.Parallel()

	const gateway, openRouter = "http://litellm.internal/v1", "https://openrouter.ai/api/v1"
	for _, tc := range []struct{ baseURL, model, asked, sent string }{
		{gateway, "gemini/gemini-3.8-flash", "max", "high"},
		{gateway, "gemini/gemini-3.8-flash", "xhigh", "high"},
		{gateway, "gemini/gemini-3.8-flash", "minimal", "low"},
		{gateway, "gemini/gemini-3.8-flash", "medium", "medium"},
		{gateway, "gemini/gemini-3.5-flash-lite", "minimal", "minimal"},
		{gateway, "gemini/gemini-2.5-flash-lite", "max", "high"},
		{gateway, "gemini/gemini-helium", "xhigh", "xhigh"},
		{gateway, "vertex_ai/gemini-4-neon", "max", "xhigh"},
		{"https://generativelanguage.googleapis.com/v1beta/openai", "gemini-4-neon", "minimal", "low"},
		{gateway, "gemini/gemma-4-31b-it", "low", "low"},
		{openRouter, "google/gemini-3.8-flash", "max", "max"},
	} {
		body, warnings := hostCall(t, tc.baseURL, tc.model, llms.WithReasoning(llms.ReasoningEffort(tc.asked), 0))
		sent := body["reasoning_effort"]
		if asObject, ok := body["reasoning"].(map[string]any); ok {
			sent = asObject["effort"]
		}
		assert.Equal(t, tc.sent, sent, "%s asked for %s", tc.model, tc.asked)
		assert.Equal(t, tc.sent != tc.asked, warnings["WithReasoning"].Kind == llms.WarningClamp, "%s asked for %s", tc.model, tc.asked)
	}
}
