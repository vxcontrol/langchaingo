package anthropic_test

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

func TestALatestAliasIsRefusedWhatTheNewestReleaseOfItsTierRefuses(t *testing.T) {
	t.Parallel()

	for _, model := range []string{
		"claude-opus-latest", "~anthropic/claude-opus-latest", "claude-fable-latest",
		"claude-sonnet-latest", "~anthropic/claude-sonnet-latest",
	} {
		body, _, err := generateRecording(t, model, llms.WithReasoningDisabled())
		var off *reasoning.ErrReasoningOffUnsupported
		require.ErrorAs(t, err, &off, model)
		require.Nil(t, body, "%s: the request must not be sent", model)
	}

	tool := llms.Tool{Type: "function", Function: &llms.FunctionDefinition{
		Name: "lookup", Parameters: map[string]any{"type": "object"},
	}}
	for _, model := range []string{
		"claude-opus-latest", "claude-sonnet-latest", "claude-fable-latest", "~anthropic/claude-sonnet-latest",
	} {
		for _, choice := range []any{"required", llms.ToolChoice{Type: "function", Function: &llms.FunctionReference{Name: "lookup"}}} {
			body, _, err := generateRecording(t, model, llms.WithTools([]llms.Tool{tool}), llms.WithToolChoice(choice))
			var forced *reasoning.ErrForcedToolChoiceUnsupported
			require.ErrorAs(t, err, &forced, "%s %#v", model, choice)
			require.Nil(t, body, "%s: the request must not be sent", model)
		}
	}
}

func TestTheHaikuLatestAliasIsSentNoSampling(t *testing.T) {
	t.Parallel()

	body, resp, err := generateRecording(t, "claude-haiku-latest", llms.WithTemperature(0.5), llms.WithTopP(0.9))
	require.NoError(t, err)
	require.NotContains(t, body, "temperature")
	require.NotContains(t, body, "top_p")
	got := warningsByOption(resp.Warnings)
	require.Equal(t, llms.WarningDrop, got["WithTemperature"].Kind, "%v", resp.Warnings)
	require.Equal(t, llms.WarningDrop, got["WithTopP"].Kind, "%v", resp.Warnings)
}
