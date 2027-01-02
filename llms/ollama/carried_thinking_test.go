package ollama

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

func TestATurnCarriedFromAnotherVendorKeepsItsTextAndThinking(t *testing.T) {
	t.Parallel()

	call := func(thought *reasoning.ContentReasoning) llms.ToolCall {
		return llms.ToolCall{
			ID: "c1", Type: "function", FunctionCall: &llms.FunctionCall{Name: "f", Arguments: "{}"}, Reasoning: thought,
		}
	}
	sealed := &reasoning.ContentReasoning{Blocks: []reasoning.Block{{ID: "rs_2", Redacted: []byte("sealed")}}}

	for name, test := range map[string]struct {
		parts          []llms.ContentPart
		text, thinking string
	}{
		"reasoning after the text of GPT": {
			parts: []llms.ContentPart{
				llms.TextPartWithReasoning("checking", &reasoning.ContentReasoning{Content: "need both"}),
				call(nil),
				llms.TextPartWithReasoning("", sealed),
			},
			text: "checking", thinking: "need both",
		},
		"thought Gemini keeps on the call": {
			parts: []llms.ContentPart{
				llms.TextPart("checking"),
				call(&reasoning.ContentReasoning{Content: "need both", Signature: []byte("gemini")}),
			},
			text: "checking", thinking: "need both",
		},
		"two texts": {
			parts: []llms.ContentPart{llms.TextPart(""), llms.TextPart("one"), llms.TextPart("two"), call(nil)},
			text:  "one\n\nnext part of text\n\ntwo",
		},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			sent, err := (&LLM{}).convertMessageContent(llms.MessageContent{Role: llms.ChatMessageTypeAI, Parts: test.parts})
			require.NoError(t, err)
			require.Len(t, sent, 1)
			assert.Equal(t, test.text, sent[0].Content)
			assert.Equal(t, test.thinking, sent[0].Thinking)
		})
	}
}
