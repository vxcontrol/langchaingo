package anthropic_test

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/anthropic"
)

const warningsTestModel = "claude-sonnet-4-5"

func generateForWarnings(t *testing.T, callOpts ...llms.CallOption) *llms.ContentResponse {
	t.Helper()
	return generateForModel(t, warningsTestModel, callOpts...)
}

func generateForModel(t *testing.T, model string, callOpts ...llms.CallOption) *llms.ContentResponse {
	t.Helper()

	resp, _ := generateForModelSending(t, model, callOpts...)
	return resp
}

func generateForModelSending(
	t *testing.T, model string, callOpts ...llms.CallOption,
) (*llms.ContentResponse, map[string]any) {
	t.Helper()

	var body []byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"msg_test","type":"message","role":"assistant",` +
			`"model":"` + model + `","content":[{"type":"text","text":"ok"}],` +
			`"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`))
	}))
	t.Cleanup(srv.Close)

	llm, err := anthropic.New(
		anthropic.WithToken("test-key"),
		anthropic.WithBaseURL(srv.URL),
		anthropic.WithModel(model),
	)
	require.NoError(t, err)

	messages := []llms.MessageContent{{
		Role:  llms.ChatMessageTypeHuman,
		Parts: []llms.ContentPart{llms.TextPart("hi")},
	}}
	resp, err := llm.GenerateContent(t.Context(), messages, callOpts...)
	require.NoError(t, err)
	var sent map[string]any
	require.NoError(t, json.Unmarshal(body, &sent))
	return resp, sent
}

func warningsByOption(warnings []llms.Warning) map[string]llms.Warning {
	byOption := make(map[string]llms.Warning, len(warnings))
	for _, w := range warnings {
		byOption[w.Option] = w
	}
	return byOption
}

func warningsFor(warnings []llms.Warning, option string) []llms.Warning {
	var found []llms.Warning
	for _, w := range warnings {
		if w.Option == option {
			found = append(found, w)
		}
	}
	return found
}

func TestThinkingTakesTheSamplingParamsAndSaysSo(t *testing.T) {
	t.Parallel()

	resp := generateForWarnings(t,
		llms.WithReasoning(llms.ReasoningMedium, 4096),
		llms.WithMaxTokens(4096),
		llms.WithTemperature(0.2),
		llms.WithTopP(0.9),
		llms.WithTopK(40),
	)

	got := warningsByOption(resp.Warnings)

	temperature, ok := got["WithTemperature"]
	require.True(t, ok, "no temperature warning in %v", resp.Warnings)
	require.Equal(t, llms.WarningSubstitute, temperature.Kind)
	require.Equal(t, "0.2", temperature.Asked)
	require.Equal(t, "1", temperature.Sent)

	for _, option := range []string{"WithTopP", "WithTopK"} {
		w, ok := got[option]
		require.True(t, ok, "no %s warning in %v", option, resp.Warnings)
		require.Equal(t, llms.WarningDrop, w.Kind)
		require.Empty(t, w.Sent)
	}

	require.NotContains(t, got, "WithMaxTokens",
		"the answer limit fits the budget here, so nothing should be raised")
}

func TestAnAnswerLimitRaisedForTheBudgetIsReported(t *testing.T) {
	t.Parallel()

	resp := generateForWarnings(t,
		llms.WithReasoning(llms.ReasoningMedium, 4096),
		llms.WithMaxTokens(1000),
	)

	limit, ok := warningsByOption(resp.Warnings)["WithMaxTokens"]
	require.True(t, ok, "no max-tokens warning in %v", resp.Warnings)
	require.Equal(t, llms.WarningClamp, limit.Kind)
	require.Equal(t, "1000", limit.Asked)
	require.Equal(t, "2048", limit.Sent)
}

func TestATemperatureClaudeRunsAtAnywayIsDroppedSilently(t *testing.T) {
	t.Parallel()

	resp, sent := generateForModelSending(t, "claude-sonnet-5", llms.WithTemperature(1), llms.WithTopP(0.99))
	require.NotContains(t, sent, "temperature")
	require.NotContains(t, sent, "top_p")
	require.Empty(t, resp.Warnings)

	resp, _ = generateForModelSending(t, "claude-sonnet-5", llms.WithTemperature(0.5), llms.WithTopP(1))
	require.Contains(t, warningsByOption(resp.Warnings), "WithTemperature")
	require.Contains(t, warningsByOption(resp.Warnings), "WithTopP")
}

func TestARequestThatKeepsItsSamplingCarriesNoWarnings(t *testing.T) {
	t.Parallel()

	resp := generateForWarnings(t,
		llms.WithTemperature(0.2),
		llms.WithMaxTokens(4096),
	)
	require.Empty(t, resp.Warnings)
}

func TestOptionsThisDoorBuildsNoFieldForAreReported(t *testing.T) {
	t.Parallel()

	resp := generateForWarnings(t,
		llms.WithMinP(0.05), llms.WithRepetitionPenalty(1.1),
		llms.WithFrequencyPenalty(0.7), llms.WithPresencePenalty(0.25),
		llms.WithN(3), llms.WithCandidateCount(2),
		llms.WithLogProbs(true), llms.WithTopLogProbs(4),
	)

	got := warningsByOption(resp.Warnings)
	for option, asked := range map[string]string{
		"WithMinP": "0.05", "WithRepetitionPenalty": "1.1",
		"WithFrequencyPenalty": "0.7", "WithPresencePenalty": "0.25",
		"WithN": "3", "WithCandidateCount": "2",
		"WithLogProbs": "true", "WithTopLogProbs": "4",
	} {
		w, ok := got[option]
		require.True(t, ok, "no %s warning in %v", option, resp.Warnings)
		require.Equal(t, llms.WarningDrop, w.Kind)
		require.Equal(t, asked, w.Asked)
	}
}

func TestAThinkingBudgetCutToFitTheAnswerLimitIsReported(t *testing.T) {
	t.Parallel()

	resp, sent := generateForModelSending(t, warningsTestModel,
		llms.WithMaxTokens(4096), llms.WithReasoning(llms.ReasoningMedium, 30000))

	var clamp *llms.Warning
	for _, w := range warningsFor(resp.Warnings, "WithReasoning") {
		if w.Kind == llms.WarningClamp {
			clamp = &w
		}
	}
	require.NotNil(t, clamp, "no budget clamp in %v", resp.Warnings)
	require.Equal(t, "30000 tokens", clamp.Asked)
	require.Equal(t, "2730 tokens", clamp.Sent)

	thinking, ok := sent["thinking"].(map[string]any)
	require.True(t, ok, "no thinking on the wire: %v", sent)
	require.EqualValues(t, 2730, thinking["budget_tokens"], "the warning reports the budget the request carries")
}

func TestAThinkingMechanismTheModelDoesNotOfferIsReported(t *testing.T) {
	t.Parallel()

	resp := generateForWarnings(t, llms.WithAdaptiveReasoning(llms.ReasoningHigh))

	w, ok := warningsByOption(resp.Warnings)["WithAdaptiveReasoning"]
	require.True(t, ok, "no mechanism warning in %v", resp.Warnings)
	require.Equal(t, llms.WarningSubstitute, w.Kind)
	require.Equal(t, "adaptive", w.Asked)
	require.Equal(t, "enabled", w.Sent)
}

func TestAskingForWhatTheDoorAlreadyDoesIsNotALoss(t *testing.T) {
	t.Parallel()

	resp := generateForWarnings(t,
		llms.WithMaxTokens(4096),
		llms.WithLogProbs(false), llms.WithN(1), llms.WithCandidateCount(1),
		llms.WithTopLogProbs(0), llms.WithFrequencyPenalty(0),
	)

	require.Empty(t, resp.Warnings,
		"a single choice with no logprobs and no penalty is what the door sends anyway")
}

func TestAnEffortLoweredToWhatTheModelTakesIsReported(t *testing.T) {
	t.Parallel()

	resp := generateForModel(t, "claude-sonnet-4-6",
		llms.WithMaxTokens(8192), llms.WithAdaptiveReasoning(llms.ReasoningXHigh))

	w, ok := warningsByOption(resp.Warnings)["WithReasoning"]
	require.True(t, ok, "no reasoning warning in %v", resp.Warnings)
	require.Equal(t, llms.WarningClamp, w.Kind)
	require.Equal(t, "xhigh", w.Asked)
	require.Equal(t, "high", w.Sent)
}

func TestAskingForJSONOnADoorThatSendsNoneIsReported(t *testing.T) {
	t.Parallel()

	resp := generateForWarnings(t, llms.WithJSONMode())

	w, ok := warningsByOption(resp.Warnings)["WithJSONMode"]
	require.True(t, ok, "no json-mode warning in %v", resp.Warnings)
	require.Equal(t, llms.WarningDrop, w.Kind)
	require.Equal(t, "true", w.Asked)
}

func TestExtraBodyThisDoorCannotMergeIsReported(t *testing.T) {
	t.Parallel()

	resp := generateForWarnings(t, llms.WithExtraBody(map[string]any{"enable_thinking": false, "chat_template_kwargs": map[string]any{}}))

	w, ok := warningsByOption(resp.Warnings)["WithExtraBody"]
	require.True(t, ok, "no extra-body warning in %v", resp.Warnings)
	require.Equal(t, llms.WarningDrop, w.Kind)
	require.Equal(t, "chat_template_kwargs, enable_thinking", w.Asked)
}

func TestAnInferenceSpeedTheDoorSendsIsNotReportedLost(t *testing.T) {
	t.Parallel()

	resp := generateForModel(t, "claude-opus-5", llms.WithInferenceSpeed("fast"))
	for _, w := range resp.Warnings {
		require.NotEqual(t, "WithInferenceSpeed", w.Option, "the speed reached the wire: %+v", w)
	}
}

func TestTheExtraBodyDropNamesTheDoorsOwnReason(t *testing.T) {
	t.Parallel()

	resp := generateForWarnings(t, llms.WithExtraBody(map[string]any{"metadata": map[string]any{"user_id": "u"}}))
	for _, w := range resp.Warnings {
		if w.Option == "WithExtraBody" {
			require.Equal(t, "the door does not forward extra body fields", w.Reason, "this door marshals its own payload")
			return
		}
	}
	t.Fatalf("the dropped extra body went unreported: %v", resp.Warnings)
}

func temperatureWarnings(resp *llms.ContentResponse) []llms.Warning {
	var found []llms.Warning
	for _, w := range resp.Warnings {
		if w.Option == "WithTemperature" {
			found = append(found, w)
		}
	}
	return found
}

func TestATemperatureOutsideClaudesRangeIsClampedAndReported(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		asked, sent float64
		reported    bool
	}{
		{asked: 1.5, sent: 1, reported: true},
		{asked: -0.5, sent: 0, reported: true},
		{asked: 0.7, sent: 0.7},
		{asked: 0, sent: 0},
		{asked: 1, sent: 1},
	} {
		resp, body := generateForModelSending(t, "claude-sonnet-4-5", llms.WithTemperature(tc.asked))

		require.Contains(t, body, "temperature", "asked %v", tc.asked)
		require.InDelta(t, tc.sent, body["temperature"], 1e-9, "asked %v", tc.asked)
		clamps := temperatureWarnings(resp)
		if !tc.reported {
			require.Empty(t, clamps, "asked %v", tc.asked)
			continue
		}
		require.Len(t, clamps, 1, "asked %v", tc.asked)
		require.Equal(t, llms.WarningClamp, clamps[0].Kind)
		require.Equal(t, strconv.FormatFloat(tc.asked, 'g', -1, 64), clamps[0].Asked)
		require.Equal(t, strconv.FormatFloat(tc.sent, 'g', -1, 64), clamps[0].Sent)
	}
}

func TestATemperatureADoorRuleDropsIsReportedOnceWithTheCallersValue(t *testing.T) {
	t.Parallel()

	resp, body := generateForModelSending(t, "claude-opus-5-5", llms.WithTemperature(1.5))

	require.NotContains(t, body, "temperature")
	reported := temperatureWarnings(resp)
	require.Len(t, reported, 1, "%v", reported)
	require.Equal(t, llms.WarningDrop, reported[0].Kind)
	require.Equal(t, "1.5", reported[0].Asked)
	require.Empty(t, reported[0].Sent)
}

func TestTheClaudeRangeLeavesAnotherModelsTemperatureAlone(t *testing.T) {
	t.Parallel()

	resp, body := generateForModelSending(t, "deepseek-chat", llms.WithTemperature(1.5))

	require.InDelta(t, 1.5, body["temperature"], 1e-9)
	require.Empty(t, temperatureWarnings(resp))
}

func TestClaudeSonnet55TurnedOffSendsNoEffortBesideItsLowestSetting(t *testing.T) {
	t.Parallel()

	_, body := generateForModelSending(t, "claude-sonnet-5-5", func(o *llms.CallOptions) {
		o.Reasoning = &llms.ReasoningConfig{Mode: llms.ReasoningOff, Effort: llms.ReasoningXHigh}
	})
	require.Equal(t, map[string]any{"type": "between_tools"}, body["thinking"])
	require.NotContains(t, body, "output_config", "between_tools is refused above effort high")
}

func TestTurningThinkingOffOnClaudeSonnet55SendsItsLowestSetting(t *testing.T) {
	t.Parallel()

	resp, body := generateForModelSending(t, "claude-sonnet-5-5", llms.WithReasoningDisabled())
	require.Equal(t, map[string]any{"type": "between_tools"}, body["thinking"])
	var floors []llms.Warning
	for _, w := range resp.Warnings {
		if w.Option == "WithReasoningDisabled" {
			floors = append(floors, w)
		}
	}
	require.Len(t, floors, 1)
	require.Equal(t, llms.WarningSubstitute, floors[0].Kind)
	require.Equal(t, "between_tools", floors[0].Sent)

	resp, body = generateForModelSending(t, "claude-sonnet-5", llms.WithReasoningDisabled())
	require.Equal(t, map[string]any{"type": "disabled"}, body["thinking"])
	for _, w := range resp.Warnings {
		require.NotEqual(t, "WithReasoningDisabled", w.Option, "Claude Sonnet 5 takes disabled as asked")
	}
}

func TestClaudeOpus41IsSentOnlyOneOfTemperatureAndTopP(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"claude-opus-4-1-20250805", "claude-opus-4-1"} {
		resp, body := generateForModelSending(t, model, llms.WithTemperature(0.5), llms.WithTopP(0.9))
		require.InDelta(t, 0.5, body["temperature"], 1e-9, model)
		require.NotContains(t, body, "top_p", model)
		var dropped bool
		for _, w := range resp.Warnings {
			dropped = dropped || w.Option == "WithTopP" && w.Kind == llms.WarningDrop
		}
		require.True(t, dropped, "%s: %v", model, resp.Warnings)
	}
}
