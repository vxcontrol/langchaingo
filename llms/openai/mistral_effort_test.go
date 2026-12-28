package openai

import (
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

func TestMistralReasoningModelsTakeOnlyTheHighEffort(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"mistral-small-latest", "mistral-medium-latest", "mistral-medium-3-5"} {
		for _, effort := range []llms.ReasoningEffort{llms.ReasoningLow, llms.ReasoningMedium, llms.ReasoningXHigh} {
			if body := sendForWire(t, model, llms.WithReasoning(effort, 0)); !strings.Contains(body, `"reasoning_effort":"high"`) {
				t.Errorf("%s at %s: Mistral documents only high, got body: %s", model, effort, body)
			}

			resp := sendForWarnings(t, model, llms.WithReasoning(effort, 0))
			if got := warningFor(t, resp, "WithReasoning"); got.Kind != llms.WarningClamp || got.Sent != "high" {
				t.Errorf("%s at %s: warning = %+v", model, effort, got)
			}
		}
		if body := sendForWire(t, model, llms.WithReasoning(llms.ReasoningHigh, 0)); !strings.Contains(body, `"reasoning_effort":"high"`) {
			t.Errorf("%s: high must reach the wire, got body: %s", model, body)
		}
	}
}

var mistralLarge4Routes = []struct{ baseURL, model string }{
	{mistralHostURL, "mistral-large-4"},
	{mistralHostURL, "mistral-large-4-0"},
	{mistralHostURL, "mistral-large-latest"},
	{gatewayBaseURL, "mistral/mistral-large-4"},
	{gatewayBaseURL, "mistral/mistral-large-latest"},
}

func TestMistralLarge4TakesTheThreeEffortsMistralDocuments(t *testing.T) {
	t.Parallel()

	for _, route := range append(slices.Clip(mistralLarge4Routes), struct{ baseURL, model string }{gatewayBaseURL, "mistral-large-latest"}) {
		for asked, sent := range map[llms.ReasoningEffort]string{
			llms.ReasoningLow: "low", llms.ReasoningMedium: "medium", llms.ReasoningHigh: "high",
			llms.ReasoningMinimal: "low", llms.ReasoningXHigh: "high", llms.ReasoningMax: "high",
		} {
			body, warnings := hostCall(t, route.baseURL, route.model, llms.WithReasoning(asked, 0))
			assert.Equal(t, sent, body["reasoning_effort"], "%v at %s", route, asked)

			w, reported := warnings["WithReasoning"]
			assert.Equal(t, sent != string(asked), reported, "%v at %s: %+v", route, asked, w)
			if reported {
				assert.Equal(t, llms.WarningClamp, w.Kind, "%v at %s", route, asked)
				assert.Equal(t, sent, w.Sent, "%v at %s", route, asked)
			}
		}

		for name, opts := range map[string][]llms.CallOption{
			"nothing asked": nil, "the depth left to the model": {llms.WithAdaptiveReasoning("")},
		} {
			body, warnings := hostCall(t, route.baseURL, route.model, opts...)
			assert.NotContains(t, body, "reasoning_effort", "%v, %s: the model reasons on its own", route, name)
			assert.Empty(t, warnings, "%v, %s", route, name)
		}
	}
}

func TestTurningOffMistralLarge4IsRefusedBeforeTheRequest(t *testing.T) {
	t.Parallel()

	for _, route := range mistralLarge4Routes {
		body, _, err := callRecording(t, route.baseURL, route.model, llms.WithReasoningDisabled())
		var refusal *reasoning.ErrReasoningOffUnsupported
		require.ErrorAs(t, err, &refusal, "%v: Mistral Large 4 always reasons and answers 400 to none", route)
		assert.Equal(t, route.model, refusal.Model)
		assert.Nil(t, body, "%v: the request must not be sent", route)
	}
}

func TestTurningOffMistralLarge4OnOpenRouterIsRefusedBeforeTheRequest(t *testing.T) {
	t.Parallel()

	for _, route := range []struct{ baseURL, model string }{
		{"https://openrouter.ai/api/v1", "mistralai/mistral-large-4-0"},
		{"https://openrouter.ai/api/v1", "mistralai/mistral-large-4-0-20261006"},
		{gatewayBaseURL, "openrouter/mistralai/mistral-large-4-0"},
	} {
		body, _, err := callRecording(t, route.baseURL, route.model, llms.WithReasoningDisabled())
		var refusal *reasoning.ErrReasoningOffUnsupported
		require.ErrorAs(t, err, &refusal, "%v", route)
		assert.Nil(t, body, "%v", route)
	}
}

func TestAnOffSentAsNoneAwayFromMistralCarriesNoWarning(t *testing.T) {
	t.Parallel()

	for _, route := range []struct{ baseURL, model string }{
		{"http://ollama.com/v1", "mistral-large-4"},
		{gatewayBaseURL, "gpt-5.1"},
		{gatewayBaseURL, "openai/gpt-5.1"},
	} {
		body, warnings := hostCall(t, route.baseURL, route.model, llms.WithReasoningDisabled())
		assert.Equal(t, "none", body["reasoning_effort"], "%v", route)
		assert.NotContains(t, warnings, "WithReasoningDisabled", "%v", route)
	}
}

func TestAMistralNameOnAnotherPublicHostTakesTheEffortAsAsked(t *testing.T) {
	t.Parallel()

	for _, effort := range []llms.ReasoningEffort{llms.ReasoningLow, llms.ReasoningMedium} {
		body, warnings := hostCall(t, "http://ollama.com/v1", "mistral-large-4", llms.WithReasoning(effort, 0))
		if body["reasoning_effort"] != string(effort) {
			t.Errorf("at %s: reasoning_effort = %v, want the asked level on a host that is not Mistral", effort, body["reasoning_effort"])
		}
		if w, clamped := warnings["WithReasoning"]; clamped {
			t.Errorf("at %s: unexpected warning %+v", effort, w)
		}
	}
}

func TestMistralModelsThatDoNotReasonGetNoEffort(t *testing.T) {
	t.Parallel()

	for _, model := range []string{
		"mistral-large-2512", "mistral-large-3", "ministral-8b-latest", "codestral-latest", "devstral-medium-latest",
		"mistralai/Ministral-3-14B-Reasoning-2512",
	} {
		for _, opt := range []llms.CallOption{llms.WithReasoning(llms.ReasoningHigh, 0), llms.WithReasoning("", 4096)} {
			if body := sendForWire(t, model, opt); strings.Contains(body, `"reasoning_effort"`) {
				t.Errorf("%s: Mistral names no effort for this model, got body: %s", model, body)
			}

			resp := sendForWarnings(t, model, opt)
			if got := warningFor(t, resp, "WithReasoning"); got.Kind != llms.WarningDrop {
				t.Errorf("%s: warning = %+v", model, got)
			}
		}
	}
}

func TestClaudeBehindTheOpenAIDoorKeepsItsTopEfforts(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"claude-sonnet-5", "anthropic/claude-opus-4-7"} {
		for _, effort := range []llms.ReasoningEffort{llms.ReasoningXHigh, llms.ReasoningMax} {
			body := sendForWire(t, model, llms.WithReasoning(effort, 0))
			if !strings.Contains(body, `"reasoning_effort":"`+string(effort)+`"`) {
				t.Errorf("%s at %s: Anthropic serves this level off Bedrock, got body: %s", model, effort, body)
			}
		}
	}
}
