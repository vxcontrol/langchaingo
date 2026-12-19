package vendorcontracts

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
)

// TestEveryDoorCountsACallTheSameWay holds the numbers a flow's cost is made of to
// one meaning, whichever fields the vendor answers with.
func TestEveryDoorCountsACallTheSameWay(t *testing.T) {
	t.Parallel()

	for _, s := range subjectsOf(loadContracts(t)) {
		for _, streamed := range []bool{false, true} {
			w := s.wire("")
			model, err := openDoor(s.door, s.host, s.model, w)
			require.NoError(t, err, s.name())
			response, err := model.GenerateContent(context.Background(),
				[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, ask{}.options(streamed)...)
			require.NoError(t, err, s.name())

			written := spentCacheWrite
			if api := w.requests()[0].api; api == "generateContent" || api == "ollama" {
				written = 0
			}
			info := response.Choices[0].GenerationInfo
			spent := map[string]any{}
			for _, key := range []string{"PromptTokens", "CacheReadInputTokens", "CompletionTokens", "TotalTokens"} {
				spent[key] = info[key]
			}
			assert.Equal(t, map[string]any{
				"PromptTokens": spentInput, "CacheReadInputTokens": spentCacheRead,
				"CompletionTokens": spentOutput, "TotalTokens": spentInput + spentOutput,
			}, spent, "%s, streamed: %v", s.name(), streamed)
			if count, reported := info["CacheCreationInputTokens"]; reported || written > 0 {
				assert.Equal(t, written, count, "%s, streamed: %v", s.name(), streamed)
			}
		}
	}
}
