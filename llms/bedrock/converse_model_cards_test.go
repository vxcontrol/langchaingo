package bedrock_test

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/bedrock"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

const glm54ARN = "arn:aws:bedrock:us-east-1:123456789012:inference-profile/global.zai.glm-5.4"

func TestErgoGLMAndKimiK31AreSentTheSchemaTheirCardsList(t *testing.T) {
	t.Parallel()

	schema := llms.WithStructuredOutput(llms.StructuredOutputConfig{Name: "s", Schema: json.RawMessage(warnSchema)})
	for _, model := range []string{
		"us.amazon.ergo-1.0", "global.amazon.ergo-1.0", "us.zai.glm-5.3", "global.zai.glm-5.4", "in.moonshotai.kimi-k3.1",
	} {
		resp, body := bedrockWarningsSending(t, converseSchemaAnswer,
			[]bedrock.Option{bedrock.WithModel(model), bedrock.WithConverseAPI()}, schema)
		require.Contains(t, body["outputConfig"], "textFormat", model)
		require.Empty(t, resp.Warnings, model)

		resp, body = converseStreamSending(t, model, schema)
		require.Contains(t, body["outputConfig"], "textFormat", "%s, streamed", model)
		require.Empty(t, resp.Warnings, "%s, streamed", model)
	}
}

func TestGLMOnConverseIsSentTheEffortsItsCardLists(t *testing.T) {
	t.Parallel()

	fiveLevels := map[llms.ReasoningEffort]string{
		llms.ReasoningMinimal: "low", llms.ReasoningLow: "low", llms.ReasoningMedium: "medium",
		llms.ReasoningHigh: "high", llms.ReasoningXHigh: "xhigh", llms.ReasoningMax: "max",
	}
	threeLevels := map[llms.ReasoningEffort]string{
		llms.ReasoningMinimal: "low", llms.ReasoningLow: "low", llms.ReasoningMedium: "low",
		llms.ReasoningHigh: "high", llms.ReasoningXHigh: "high", llms.ReasoningMax: "max",
	}
	for model, levels := range map[string]map[llms.ReasoningEffort]string{
		"us.zai.glm-5.3": fiveLevels, "global.zai.glm-5.3": fiveLevels,
		"us.zai.glm-5.4": threeLevels, glm54ARN: threeLevels,
	} {
		for asked, sent := range levels {
			resp, body := bedrockWarningsSending(t, converseAnswer,
				[]bedrock.Option{bedrock.WithModel(model), bedrock.WithConverseAPI()}, llms.WithReasoning(asked, 0))
			require.Equal(t, map[string]any{"reasoning_effort": sent}, body["additionalModelRequestFields"], "%s at %s", model, asked)
			if string(asked) == sent {
				require.Empty(t, resp.Warnings, "%s at %s", model, asked)
				continue
			}
			require.Len(t, resp.Warnings, 1, "%s at %s", model, asked)
			require.Equal(t, llms.WarningClamp, resp.Warnings[0].Kind, "%s at %s", model, asked)
			require.Equal(t, sent, resp.Warnings[0].Sent, "%s at %s", model, asked)
		}

		for name, unasked := range map[string][]llms.CallOption{
			"nothing asked": nil, "depth left to the model": {llms.WithAdaptiveReasoning(llms.ReasoningNone)},
		} {
			resp, body := bedrockWarningsSending(t, converseAnswer,
				[]bedrock.Option{bedrock.WithModel(model), bedrock.WithConverseAPI()}, unasked...)
			require.NotContains(t, body, "additionalModelRequestFields", "%s, %s", model, name)
			require.Empty(t, resp.Warnings, "%s, %s", model, name)
		}
	}
}

func TestOffIsRefusedBeforeTheNetworkWhereTheCardGivesConverseNoWayToAskForIt(t *testing.T) {
	t.Parallel()

	converse := []bedrock.Option{bedrock.WithConverseAPI()}
	for _, tc := range []struct {
		model string
		opts  []bedrock.Option
	}{
		{"us.amazon.ergo-1.0", converse},
		{"global.amazon.ergo-1.0", converse},
		{"us.amazon.ergo-1.0", nil},
		{"us.zai.glm-5.3", converse},
		{"us.zai.glm-5.4", converse},
		{glm54ARN, converse},
		{"us.moonshotai.kimi-k3.1", converse},
		{"us.openai.gpt-6.3-astra", converse},
		{"us.openai.gpt-6.2-astra", converse},
		{"us.openai.gpt-6.2-cyber", converse},
		{"arn:aws:bedrock:us-east-1:123456789012:inference-profile/global.openai.gpt-6.2-sol", converse},
		{"us.openai.gpt-6.1-sol", converse},
		{"us.openai.gpt-6.1-terra", converse},
		{"us.openai.gpt-6-astra", converse},
		{"us.openai.gpt-5.6-luna", converse},
		{"us.openai.gpt-5.5", converse},
	} {
		for name, off := range map[string]llms.CallOption{
			"disabled": llms.WithReasoningDisabled(), "effort none": llms.WithReasoning("none", 0),
		} {
			llm, sent := legacyLLMCapturing(t, converseAnswer, append([]bedrock.Option{bedrock.WithModel(tc.model)}, tc.opts...)...)
			_, err := llm.GenerateContent(t.Context(),
				[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, off)
			var refused *reasoning.ErrReasoningOffUnsupported
			require.ErrorAs(t, err, &refused, "%s, %s", tc.model, name)
			require.Empty(t, *sent, "%s, %s: refused before the network", tc.model, name)
		}
	}
}

func TestOffGoesOutAsTheEffortNoneWhereTheCardListsIt(t *testing.T) {
	t.Parallel()

	none := map[string]any{"effort": "none"}
	for _, model := range []string{
		"us.openai.gpt-6-sol", "global.openai.gpt-6-luna", "openai.gpt-daybreak-blue-6-sol", "xai.grok-4.3",
		"arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.openai.gpt-6-sol",
	} {
		for name, off := range map[string]llms.CallOption{
			"disabled": llms.WithReasoningDisabled(), "effort none": llms.WithReasoning("none", 0),
		} {
			resp, body := bedrockWarningsSending(t, converseAnswer,
				[]bedrock.Option{bedrock.WithModel(model), bedrock.WithConverseAPI()}, off)
			require.Equal(t, map[string]any{"reasoning": none}, body["additionalModelRequestFields"], "%s, %s", model, name)
			require.Empty(t, resp.Warnings, "%s, %s", model, name)
		}
	}

	_, body := bedrockWarningsSending(t, converseSchemaAnswer,
		[]bedrock.Option{bedrock.WithModel("us.openai.gpt-6-sol"), bedrock.WithConverseAPI()}, llms.WithReasoningDisabled(),
		llms.WithStructuredOutput(llms.StructuredOutputConfig{Name: "s", Schema: json.RawMessage(warnSchema)}))
	require.Equal(t, map[string]any{
		"reasoning": none, "text": map[string]any{"format": map[string]any{"strict": true}},
	}, body["additionalModelRequestFields"], "beside a schema")

	resp, body := bedrockWarningsSending(t, converseAnswer,
		[]bedrock.Option{bedrock.WithModel("us.openai.gpt-6.4-sol"), bedrock.WithConverseAPI()}, llms.WithReasoningDisabled())
	require.Equal(t, map[string]any{"reasoning": none}, body["additionalModelRequestFields"], "the newest Sol that documents an off")
	require.Equal(t, llms.WarningInherit, bedrockWarningsByOption(resp.Warnings)["WithReasoningDisabled"].Kind)
}

func TestAnEffortTheCardKeepsOffConverseIsDroppedWithAWarning(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"us.amazon.ergo-1.0", "us.moonshotai.kimi-k3.1"} {
		for _, effort := range []llms.ReasoningEffort{llms.ReasoningLow, llms.ReasoningMax} {
			resp, body := bedrockWarningsSending(t, converseAnswer,
				[]bedrock.Option{bedrock.WithModel(model), bedrock.WithConverseAPI()}, llms.WithReasoning(effort, 0))
			require.NotContains(t, body, "additionalModelRequestFields", model)
			require.Len(t, resp.Warnings, 1, "%s: %v", model, resp.Warnings)
			require.Equal(t, llms.WarningDrop, resp.Warnings[0].Kind, model)
			require.Equal(t, string(effort), resp.Warnings[0].Asked, model)
		}

		resp, body := bedrockWarningsSending(t, converseAnswer,
			[]bedrock.Option{bedrock.WithModel(model), bedrock.WithConverseAPI()}, llms.WithAdaptiveReasoning(llms.ReasoningNone))
		require.NotContains(t, body, "additionalModelRequestFields", model)
		require.Empty(t, resp.Warnings, "%s thinks at its own depth, as asked", model)
	}
}
