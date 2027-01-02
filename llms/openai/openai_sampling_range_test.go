package openai

import (
	"strconv"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
)

func TestChatCompletionsTakesTopPAboveZeroOnAReasoningModel(t *testing.T) {
	t.Parallel()

	const openAI = "https://api.openai.com/v1"
	for _, model := range []string{"gpt-6-luna", "gpt-5.4-mini"} {
		body, warnings := hostCall(t, openAI, model, llms.WithReasoningDisabled(), llms.WithTopP(0), llms.WithTemperature(2.5))
		require.InDelta(t, 0.01, body["top_p"], 0, model)
		require.InDelta(t, 2, body["temperature"], 0, model)
		assert.Equal(t, llms.WarningClamp, warnings["WithTopP"].Kind, model)
		assert.Equal(t, "0.01", warnings["WithTopP"].Sent, model)
		assert.Equal(t, "Chat Completions takes a top_p above 0 and up to 1 for this model", warnings["WithTopP"].Reason, model)
		assert.Equal(t, "OpenAI takes a temperature from 0 to 2", warnings["WithTemperature"].Reason, model)

		body, _ = hostCall(t, openAI, model, llms.WithReasoningDisabled(), llms.WithTopP(-0.5))
		require.InDelta(t, 0.01, body["top_p"], 0, model)
	}

	body, warnings := hostCall(t, openAI, "gpt-6-luna", llms.WithReasoningDisabled(), llms.WithTopP(0.2))
	require.InDelta(t, 0.2, body["top_p"], 0)
	require.NotContains(t, warnings, "WithTopP")

	body, _ = hostCall(t, openAI, "gpt-4.1-mini", llms.WithTopP(0))
	require.InDelta(t, 0, body["top_p"], 0, "a model that does not reason takes 0")

	body, resp, err := callRecording(t, openAI, "gpt-6-luna", llms.WithReasoning(llms.ReasoningHigh, 0), llms.WithTopP(0))
	require.NoError(t, err)
	require.NotContains(t, body, "top_p", "thinking refuses any top_p")
	var kinds []llms.WarningKind
	for _, w := range resp.Warnings {
		if w.Option == "WithTopP" {
			kinds = append(kinds, w.Kind)
		}
	}
	require.Equal(t, []llms.WarningKind{llms.WarningDrop}, kinds)
}

func TestAResponsesCallKeepsItsSamplingInTheRangesOpenAITakes(t *testing.T) {
	t.Parallel()

	human := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}
	off := llms.WithReasoningDisabled()
	program := llms.WithExtraBody(map[string]any{"access_programs": map[string]any{"cyber": "standard"}})
	for _, route := range []struct {
		model  string
		client []Option
		opts   []llms.CallOption
	}{
		{"gpt-6-luna", []Option{WithDaybreak(DaybreakBlue)}, []llms.CallOption{off}},
		{"gpt-6-luna", nil, []llms.CallOption{off, program}},
		{"gpt-4.1", nil, []llms.CallOption{program}},
		{"gpt-6.1-terra", nil, []llms.CallOption{off, lookupTool}},
		{"gpt-5.6-cyber", nil, []llms.CallOption{off}},
		{"gpt-5.3-codex", nil, nil},
	} {
		for _, tc := range []struct{ temperature, topP, sentTemperature, sentTopP float64 }{
			{2.5, 1.5, 2, 1}, {-0.5, -0.5, 0, 0}, {0, 0, 0, 0}, {0.3, 0.8, 0.3, 0.8}, {2, 1, 2, 1},
		} {
			what := []any{"%s, temperature %g, top_p %g", route.model, tc.temperature, tc.topP}
			call := callNamingItsModel(t, route.model, route.client, human,
				append(route.opts, llms.WithTemperature(tc.temperature), llms.WithTopP(tc.topP))...)
			require.NoError(t, call.err, what...)
			require.Equal(t, "/v1/responses", call.path, what...)
			require.InDelta(t, tc.sentTemperature, call.body["temperature"], 0, what...)
			require.InDelta(t, tc.sentTopP, call.body["top_p"], 0, what...)

			var want []llms.Warning
			clamped := func(option string, asked, sent float64, reason string) {
				if asked != sent {
					want = append(want, llms.Warning{
						Kind: llms.WarningClamp, Option: option, Model: route.model,
						Asked: strconv.FormatFloat(asked, 'g', -1, 64), Sent: strconv.FormatFloat(sent, 'g', -1, 64), Reason: reason,
					})
				}
			}
			clamped("WithTemperature", tc.temperature, tc.sentTemperature, "OpenAI takes a temperature from 0 to 2")
			clamped("WithTopP", tc.topP, tc.sentTopP, "OpenAI takes a top_p from 0 to 1")
			require.Equal(t, want, call.resp.Warnings, what...)
		}
	}

	thinking := callOver(t, []Option{WithModel("gpt-6.1-terra")}, human, lookupTool, llms.WithTemperature(2.5), llms.WithTopP(-0.5))
	require.Equal(t, "responses", thinking.outcome())
	require.NotContains(t, thinking.body, "temperature")
	require.NotContains(t, thinking.body, "top_p")
	require.Len(t, thinking.resp.Warnings, 2)
	for _, w := range thinking.resp.Warnings {
		require.Equal(t, llms.WarningDrop, w.Kind, w.Option)
	}
}
