package vendorcontracts

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

// TestAToolTurnContinuesAtAnotherVendor takes one model of every vendor on every
// host: the first calls a tool, its turn is stored as JSON, and the second gets it
// with the result, once as it was and once with its reasoning cleared.
func TestAToolTurnContinuesAtAnotherVendor(t *testing.T) {
	t.Parallel()

	var hosts []*subject
	seen := map[string]bool{}
	for _, s := range subjectsOf(loadContracts(t)) {
		if key := s.door + " " + s.host + " " + familyOf(s); !seen[key] {
			seen[key] = true
			hosts = append(hosts, s)
		}
	}
	require.Greater(t, len(hosts), 20)

	opened, err := base64.StdEncoding.DecodeString(thoughtSeal)
	require.NoError(t, err)
	seals := []string{thoughtSeal, string(opened), base64.StdEncoding.EncodeToString([]byte(thoughtSeal))}
	a := ask{effort: llms.ReasoningHigh, tools: true}
	for i, from := range hosts {
		t.Run(from.name(), func(t *testing.T) {
			t.Parallel()

			turn, err := from.toolTurn(a, i%2 == 0)
			require.NoError(t, err)
			stored, err := json.Marshal(turn)
			require.NoError(t, err)

			for j, to := range hosts {
				for _, cleared := range []bool{false, true} {
					var history []llms.MessageContent
					require.NoError(t, json.Unmarshal(stored, &history))
					if cleared {
						clearReasoning(history)
					}
					body, err := to.continues(history, a, (i+j)%2 == 0)
					require.NoError(t, err, "%s, reasoning cleared: %v", to.name(), cleared)

					assert.Contains(t, body, "Oslo", "%s: the call", to.name())
					assert.Contains(t, body, toolResult, "%s: the result of the call", to.name())
					if familyOf(from) != familyOf(to) {
						for _, seal := range seals {
							assert.NotContains(t, body, seal, "%s: a seal only its author reads", to.name())
						}
					}
					if !cleared && strings.HasPrefix(to.any().replay, "messages[].reasoning_content") &&
						strings.Contains(string(stored), thoughtText) {
						assert.Contains(t, body, thoughtText, "%s: the readable thought", to.name())
					}
				}
			}
		})
	}
}

func clearReasoning(history []llms.MessageContent) {
	for _, message := range history {
		for i, part := range message.Parts {
			switch p := part.(type) {
			case llms.TextContent:
				p.Reasoning = nil
				message.Parts[i] = p
			case llms.ToolCall:
				p.Reasoning = nil
				message.Parts[i] = p
			}
		}
	}
}

func (s *subject) continues(history []llms.MessageContent, a ask, streamed bool) (string, error) {
	w := s.wire("")
	model, err := openDoor(s.door, s.host, s.model, w)
	if err != nil {
		return "", err
	}
	question := llms.TextParts(llms.ChatMessageTypeHuman, "What is the weather in the city?")
	if _, err := model.GenerateContent(context.Background(),
		append([]llms.MessageContent{question}, history...), a.options(streamed)...); err != nil {
		return "", err
	}
	return w.requests()[0].raw, nil
}

func familyOf(s *subject) string {
	switch {
	case s.speaksClaude(), strings.Contains(s.model, "claude"):
		return "claude"
	case s.door == "googleai", s.door == "vertex", strings.Contains(s.model, "gemini"):
		return "google"
	case s.door == "openai" && strings.Contains(s.model, "gpt-"):
		return "openai"
	}
	host, _, _ := strings.Cut(s.host, "/")
	return s.door + " " + string(rune('0'+int(reasoning.ServedBy(s.model, host)))) + " " + host
}
