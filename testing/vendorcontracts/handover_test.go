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
// with the result.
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
			thought := strings.Contains(string(stored), thoughtText)

			for j, to := range hosts {
				var history []llms.MessageContent
				require.NoError(t, json.Unmarshal(stored, &history))
				question := llms.TextParts(llms.ChatMessageTypeHuman, "What is the weather in the city?")
				w := to.wire("")
				model, err := openDoor(to.door, to.host, to.model, w)
				require.NoError(t, err)
				_, err = model.GenerateContent(context.Background(),
					append([]llms.MessageContent{question}, history...), a.options((i+j)%2 == 0)...)
				require.NoError(t, err, to.name())

				sent := w.requests()
				require.NotEmpty(t, sent, to.name())
				body := sent[0].raw
				assert.Contains(t, body, "Oslo", "%s: the call", to.name())
				assert.Contains(t, body, toolResult, "%s: the result of the call", to.name())
				if familyOf(from) != familyOf(to) {
					for _, seal := range seals {
						assert.NotContains(t, body, seal, "%s: a seal only its author reads", to.name())
					}
				}
				if thought && strings.HasPrefix(to.any().replay, "messages[].reasoning_content") {
					assert.Contains(t, body, thoughtText, "%s: the readable thought", to.name())
				}
			}
		})
	}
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
