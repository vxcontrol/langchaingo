package bedrockclient

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
)

func converseCall(t *testing.T, in *ConverseInput) *llms.ContentResponse {
	t.Helper()

	resp, _ := converseCallSending(t, in)
	return resp
}

func converseCallSending(t *testing.T, in *ConverseInput) (*llms.ContentResponse, *bedrockruntime.ConverseInput) {
	t.Helper()

	mockClient := &MockBedrockRuntimeClient{}
	mockClient.On("Converse", mock.Anything, mock.Anything, mock.Anything).Return(
		&bedrockruntime.ConverseOutput{
			Output: &types.ConverseOutputMemberMessage{
				Value: types.Message{
					Role:    types.ConversationRoleAssistant,
					Content: []types.ContentBlock{&types.ContentBlockMemberText{Value: "hi"}},
				},
			},
			StopReason: types.StopReasonEndTurn,
		}, nil)

	resp, err := NewConverseClient(mockClient).CreateCompletionConverse(context.Background(), in)
	require.NoError(t, err)
	mockClient.AssertNumberOfCalls(t, "Converse", 1)
	sent, ok := mockClient.Calls[0].Arguments.Get(1).(*bedrockruntime.ConverseInput)
	require.True(t, ok, "the door must hand the SDK a converse input")
	return resp, sent
}

func sentAdditionalFields(t *testing.T, sent *bedrockruntime.ConverseInput) map[string]any {
	t.Helper()

	if sent.AdditionalModelRequestFields == nil {
		return nil
	}
	raw, err := sent.AdditionalModelRequestFields.MarshalSmithyDocument()
	require.NoError(t, err)
	var fields map[string]any
	require.NoError(t, json.Unmarshal(raw, &fields))
	return fields
}

func converseWarningsByOption(warnings []llms.Warning) map[string]llms.Warning {
	byOption := make(map[string]llms.Warning, len(warnings))
	for _, w := range warnings {
		byOption[w.Option] = w
	}
	return byOption
}

func TestConverseReportsTheSamplingBudgetThinkingReshapes(t *testing.T) {
	t.Parallel()

	temperature, topP, maxTokens := 0.2, 0.9, 1000
	resp, sent := converseCallSending(t, &ConverseInput{
		Messages:        humanTurn(),
		ModelID:         "us.anthropic.claude-sonnet-4-5-v1:0",
		Temperature:     &temperature,
		TopP:            &topP,
		MaxTokens:       &maxTokens,
		ReasoningConfig: &llms.ReasoningConfig{Mode: llms.ReasoningOn, Effort: llms.ReasoningMedium},
	})

	got := converseWarningsByOption(resp.Warnings)

	temp, ok := got["WithTemperature"]
	require.True(t, ok, "no temperature warning in %v", resp.Warnings)
	require.Equal(t, llms.WarningSubstitute, temp.Kind)
	require.Equal(t, "0.2", temp.Asked)
	require.Equal(t, "1", temp.Sent)

	tp, ok := got["WithTopP"]
	require.True(t, ok, "no top-p warning in %v", resp.Warnings)
	require.Equal(t, llms.WarningDrop, tp.Kind)
	require.Empty(t, tp.Sent)

	limit, ok := got["WithMaxTokens"]
	require.True(t, ok, "no max-tokens warning in %v", resp.Warnings)
	require.Equal(t, llms.WarningClamp, limit.Kind)
	require.Equal(t, "1000", limit.Asked)
	require.Equal(t, "2048", limit.Sent)
	require.NotNil(t, sent.InferenceConfig.MaxTokens)
	require.EqualValues(t, 2048, *sent.InferenceConfig.MaxTokens, "the warning reports the limit the request carries")
}

func TestConverseReportsTopPDroppedForTemperature(t *testing.T) {
	t.Parallel()

	temperature, topP, maxTokens := 0.2, 0.9, 1000
	resp := converseCall(t, &ConverseInput{
		Messages:    humanTurn(),
		ModelID:     "us.anthropic.claude-sonnet-4-5-v1:0",
		Temperature: &temperature,
		TopP:        &topP,
		MaxTokens:   &maxTokens,
	})

	got := converseWarningsByOption(resp.Warnings)
	tp, ok := got["WithTopP"]
	require.True(t, ok, "no top-p warning in %v", resp.Warnings)
	require.Equal(t, llms.WarningDrop, tp.Kind)
	require.Equal(t, "0.9", tp.Asked)
	require.NotContains(t, got, "WithTemperature", "the temperature this model keeps is not a loss")
}

func TestConverseCarriesAPlainRequestWithoutWarnings(t *testing.T) {
	t.Parallel()

	temperature, maxTokens := 0.2, 1000
	resp := converseCall(t, &ConverseInput{
		Messages:    humanTurn(),
		ModelID:     "us.anthropic.claude-sonnet-4-5-v1:0",
		Temperature: &temperature,
		MaxTokens:   &maxTokens,
	})

	require.Empty(t, resp.Warnings)
}

func TestConverseReportsATopKThatNeverReachesTheRequest(t *testing.T) {
	t.Parallel()

	topK := 40
	resp := converseCall(t, &ConverseInput{
		Messages:        humanTurn(),
		ModelID:         "us.anthropic.claude-sonnet-4-5-v1:0",
		TopK:            &topK,
		ReasoningConfig: &llms.ReasoningConfig{Mode: llms.ReasoningOn, Effort: llms.ReasoningMedium},
	})

	w, ok := converseWarningsByOption(resp.Warnings)["WithTopK"]
	require.True(t, ok, "no top-k warning in %v", resp.Warnings)
	require.Equal(t, llms.WarningDrop, w.Kind)
	require.Equal(t, "40", w.Asked)
}

func TestConverseStaysSilentOnATopKItCarries(t *testing.T) {
	t.Parallel()

	topK := 40
	resp := converseCall(t, &ConverseInput{
		Messages: humanTurn(),
		ModelID:  "us.anthropic.claude-sonnet-4-5-v1:0",
		TopK:     &topK,
	})

	require.NotContains(t, converseWarningsByOption(resp.Warnings), "WithTopK")
}

func TestConverseStaysSilentOnATopPItCarries(t *testing.T) {
	t.Parallel()

	topP, maxTokens := 0.9, 1000
	resp, sent := converseCallSending(t, &ConverseInput{
		Messages:  humanTurn(),
		ModelID:   "us.anthropic.claude-sonnet-4-5-v1:0",
		TopP:      &topP,
		MaxTokens: &maxTokens,
	})

	require.NotNil(t, sent.InferenceConfig.TopP, "a lone top_p stays on the request")
	require.InDelta(t, topP, *sent.InferenceConfig.TopP, 1e-6)
	require.Empty(t, resp.Warnings)
}

func TestConverseReportsAThinkingBudgetItCut(t *testing.T) {
	t.Parallel()

	maxTokens := 4096
	resp, sent := converseCallSending(t, &ConverseInput{
		Messages:        humanTurn(),
		ModelID:         "us.anthropic.claude-sonnet-4-5-v1:0",
		MaxTokens:       &maxTokens,
		ReasoningConfig: &llms.ReasoningConfig{Mode: llms.ReasoningOn, Tokens: 30000},
	})

	w, ok := converseWarningsByOption(resp.Warnings)["WithReasoning"]
	require.True(t, ok, "no reasoning warning in %v", resp.Warnings)
	require.Equal(t, llms.WarningClamp, w.Kind)
	require.Equal(t, "30000 tokens", w.Asked)
	require.Equal(t, "2730 tokens", w.Sent)
	require.Equal(t, map[string]any{"type": "enabled", "budget_tokens": float64(2730)},
		sentAdditionalFields(t, sent)["thinking"], "the warning reports the budget the request carries")
}

func TestConverseReportsTheEffortItMakesOfABudget(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"us.amazon.nova-2-lite-v1:0", "us.openai.gpt-oss-120b-1:0", "us.anthropic.claude-opus-5-5"} {
		resp := converseCall(t, &ConverseInput{
			Messages:        humanTurn(),
			ModelID:         model,
			ReasoningConfig: &llms.ReasoningConfig{Mode: llms.ReasoningOn, Tokens: 2048},
		})

		w := converseWarningsByOption(resp.Warnings)["WithReasoning"]
		require.Equal(t, llms.WarningSubstitute, w.Kind, "%s: %v", model, resp.Warnings)
		require.Equal(t, "2048 tokens", w.Asked, model)
		require.Equal(t, "low", w.Sent, model)
	}
}

func TestConverseSendsTheTopEffortsBedrockServesAndReportsTheOnesItLowers(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		model  string
		effort llms.ReasoningEffort
		sent   string
	}{
		{"anthropic.claude-opus-4-6-v1:0", llms.ReasoningXHigh, "high"},
		{"us.anthropic.claude-opus-5-5", llms.ReasoningXHigh, "xhigh"},
		{"us.anthropic.claude-opus-5-5", llms.ReasoningMax, "max"},
		{"us.anthropic.claude-fable-5-1", llms.ReasoningMax, "max"},
		{"us.anthropic.claude-haiku-5-5", llms.ReasoningXHigh, "xhigh"},
		{"us.anthropic.claude-haiku-5-5", llms.ReasoningMax, "max"},
	} {
		maxTokens := 8000
		resp, sent := converseCallSending(t, &ConverseInput{
			Messages:        humanTurn(),
			ModelID:         tc.model,
			MaxTokens:       &maxTokens,
			ReasoningConfig: &llms.ReasoningConfig{Mode: llms.ReasoningOn, Effort: tc.effort},
		})

		outputConfig, _ := sentAdditionalFields(t, sent)["output_config"].(map[string]any)
		require.Equal(t, tc.sent, outputConfig["effort"], "%s at %s", tc.model, tc.effort)
		w, lowered := converseWarningsByOption(resp.Warnings)["WithReasoning"]
		require.Equal(t, tc.sent != string(tc.effort), lowered, "%s at %s: %v", tc.model, tc.effort, resp.Warnings)
		if lowered {
			require.Equal(t, llms.WarningClamp, w.Kind, tc.model)
			require.Equal(t, string(tc.effort), w.Asked, tc.model)
			require.Equal(t, tc.sent, w.Sent, tc.model)
		}
	}
}

func TestConverseReportsAToolChoiceItTurnsIntoAuto(t *testing.T) {
	t.Parallel()

	resp := converseCall(t, &ConverseInput{
		Messages: []Message{
			{Role: llms.ChatMessageTypeHuman, Content: "hi", Type: "text"},
			{Role: llms.ChatMessageTypeAI, Type: "tool_use", ToolCall: &ToolCall{
				ID: "t1", Name: "get_weather", Arguments: map[string]any{},
			}},
			{Role: llms.ChatMessageTypeTool, Type: "tool_result", ToolResult: &ToolResult{
				ToolCallID: "t1", ToolName: "get_weather", Content: "sunny",
			}},
		},
		ModelID:    "anthropic.claude-sonnet-4-5-v1:0",
		Tools:      []llms.Tool{{Type: "function", Function: &llms.FunctionDefinition{Name: "get_weather"}}},
		ToolChoice: "none",
	})

	w, ok := converseWarningsByOption(resp.Warnings)["WithToolChoice"]
	require.True(t, ok, "no tool-choice warning in %v", resp.Warnings)
	require.Equal(t, llms.WarningSubstitute, w.Kind)
	require.Equal(t, "none", w.Asked)
	require.Equal(t, "auto", w.Sent)
}

func TestConverseReadsTheEffortEveryFamilyWritesItsOwnWay(t *testing.T) {
	t.Parallel()

	maxTokens := 8192
	for _, tc := range []struct {
		model  string
		effort llms.ReasoningEffort
		wire   map[string]any
		want   *llms.Warning
	}{
		{"us.amazon.nova-2-lite-v1:0", llms.ReasoningHigh, map[string]any{
			"reasoningConfig": map[string]any{"type": "enabled", "maxReasoningEffort": "high"},
		}, nil},
		{"us.xai.grok-4.3", llms.ReasoningMax, map[string]any{
			"reasoning": map[string]any{"effort": "xhigh"},
		}, &llms.Warning{
			Kind: llms.WarningClamp, Option: "WithReasoning", Asked: "max", Sent: "xhigh",
		}},
		{"openai.gpt-oss-120b-1:0", llms.ReasoningLow, map[string]any{"reasoning_effort": "low"}, nil},
		{"openai.gpt-oss-20b-1:0", llms.ReasoningMax, map[string]any{"reasoning_effort": "high"}, &llms.Warning{
			Kind: llms.WarningClamp, Option: "WithReasoning", Asked: "max", Sent: "high",
		}},
	} {
		t.Run(tc.model, func(t *testing.T) {
			t.Parallel()

			resp, sent := converseCallSending(t, &ConverseInput{
				Messages:        humanTurn(),
				ModelID:         tc.model,
				MaxTokens:       &maxTokens,
				ReasoningConfig: &llms.ReasoningConfig{Mode: llms.ReasoningOn, Effort: tc.effort},
			})

			require.Equal(t, tc.wire, sentAdditionalFields(t, sent), "the family's own shape carries the effort")
			got, ok := converseWarningsByOption(resp.Warnings)["WithReasoning"]
			if tc.want == nil {
				require.False(t, ok, "the effort reached the wire, so nothing was lost: %v", resp.Warnings)
				return
			}
			require.True(t, ok, "no reasoning warning in %v", resp.Warnings)
			require.Equal(t, tc.want.Kind, got.Kind)
			require.Equal(t, tc.want.Asked, got.Asked)
			require.Equal(t, tc.want.Sent, got.Sent)
		})
	}
}

func TestConverseReportsAMechanismTheModelDoesNotOffer(t *testing.T) {
	t.Parallel()

	maxTokens := 8192
	resp := converseCall(t, &ConverseInput{
		Messages:  humanTurn(),
		ModelID:   "us.anthropic.claude-sonnet-4-5-v1:0",
		MaxTokens: &maxTokens,
		ReasoningConfig: &llms.ReasoningConfig{
			Mode: llms.ReasoningOn, Effort: llms.ReasoningHigh, Adaptive: true,
		},
	})

	w, ok := converseWarningsByOption(resp.Warnings)["WithAdaptiveReasoning"]
	require.True(t, ok, "no mechanism warning in %v", resp.Warnings)
	require.Equal(t, llms.WarningSubstitute, w.Kind)
	require.Equal(t, "adaptive", w.Asked)
	require.Equal(t, "enabled", w.Sent)
}
