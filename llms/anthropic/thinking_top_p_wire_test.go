package anthropic_test

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/vxcontrol/langchaingo/llms"
)

func TestAdaptiveThinkingOnClaude46KeepsTopPAboveTheFloor(t *testing.T) {
	t.Parallel()

	adaptive := func(extra ...llms.CallOption) []llms.CallOption {
		return append([]llms.CallOption{
			llms.WithAdaptiveReasoning(llms.ReasoningHigh), llms.WithMaxTokens(4096),
		}, extra...)
	}

	for _, tc := range []struct {
		name     string
		model    string
		opts     []llms.CallOption
		wantTopP any
	}{
		{"Opus 4.6: top_p above the floor reaches the wire", "claude-opus-4-6",
			adaptive(llms.WithTopP(0.97)), 0.97},
		{"Sonnet 4.6: exactly at the floor", "claude-sonnet-4-6",
			adaptive(llms.WithTopP(0.95)), 0.95},
		{"below the floor is stripped", "claude-sonnet-4-6",
			adaptive(llms.WithTopP(0.5)), nil},
		{"the caller's temperature does not cost the top_p", "claude-opus-4-6",
			adaptive(llms.WithTopP(0.97), llms.WithTemperature(1)), 0.97},
		{"Opus 4.7 rejects sampling", "claude-opus-4-7",
			adaptive(llms.WithTopP(0.97)), nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			resp, body := generateForModelSending(t, tc.model, tc.opts...)
			thinking, _ := body["thinking"].(map[string]any)
			require.Equal(t, "adaptive", thinking["type"], "%v", body)
			assert.NotContains(t, body, "temperature")
			dropped := false
			for _, w := range resp.Warnings {
				dropped = dropped || w.Option == "WithTopP" && w.Kind == llms.WarningDrop
			}
			if tc.wantTopP == nil {
				assert.NotContains(t, body, "top_p")
				assert.True(t, dropped, "%v", resp.Warnings)
			} else {
				assert.Equal(t, tc.wantTopP, body["top_p"])
				assert.False(t, dropped, "%v", resp.Warnings)
			}
		})
	}
}

func TestThinkingKeepsTopPAboveTheFloor(t *testing.T) {
	t.Parallel()

	budget := func(extra ...llms.CallOption) []llms.CallOption {
		return append([]llms.CallOption{
			llms.WithReasoning(llms.ReasoningNone, 1024), llms.WithMaxTokens(4096),
		}, extra...)
	}
	adaptive := func(extra ...llms.CallOption) []llms.CallOption {
		return append([]llms.CallOption{
			llms.WithReasoning(llms.ReasoningHigh, 0), llms.WithMaxTokens(4096),
		}, extra...)
	}

	for _, tc := range []struct {
		name     string
		model    string
		opts     []llms.CallOption
		wantTopP any
		wantTemp any
	}{
		{"budget: top_p above the floor displaces the pinned temperature", "claude-sonnet-4-5",
			budget(llms.WithTopP(0.97)), 0.97, nil},
		{"budget: exactly at the floor", "claude-sonnet-4-5",
			budget(llms.WithTopP(0.95)), 0.95, nil},
		{"budget: below the floor is stripped, temperature stays", "claude-sonnet-4-5",
			budget(llms.WithTopP(0.5)), nil, 1.0},
		{"budget: caller set both — temperature wins", "claude-sonnet-4-5",
			budget(llms.WithTopP(0.97), llms.WithTemperature(0.3)), nil, 1.0},
		{"budget: without top_p the pinned temperature stays", "claude-sonnet-4-5",
			budget(), nil, 1.0},
		{"4.6 on the budget path: top_p above the floor reaches the wire", "claude-opus-4-6",
			adaptive(llms.WithTopP(0.97)), 0.97, nil},
		{"4.6 on the budget path: below the floor is stripped", "claude-opus-4-6",
			adaptive(llms.WithTopP(0.5)), nil, 1.0},
		{"model without sampling gets neither", "claude-sonnet-5",
			adaptive(llms.WithTopP(0.97)), nil, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			body, _ := captureMessagesRequestModel(t, tc.model, tc.opts...)
			if tc.wantTopP == nil {
				assert.NotContains(t, body, "top_p")
			} else {
				assert.Equal(t, tc.wantTopP, body["top_p"])
			}
			if tc.wantTemp == nil {
				assert.NotContains(t, body, "temperature")
			} else {
				assert.Equal(t, tc.wantTemp, body["temperature"])
			}
		})
	}
}
