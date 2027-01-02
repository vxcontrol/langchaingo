package googleai

import (
	"encoding/json"
	"net/http"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

func TestAModelTurnWithNothingGeminiTakesIsLeftOut(t *testing.T) {
	t.Parallel()

	first := llms.TextParts(llms.ChatMessageTypeHuman, "Say hi.")
	second := llms.TextParts(llms.ChatMessageTypeHuman, "Now say bye.")
	thought := func(r *reasoning.ContentReasoning) llms.MessageContent {
		return llms.MessageContent{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{llms.TextPartWithReasoning("", r)}}
	}
	call := llms.MessageContent{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{llms.ToolCall{
		ID: "c1", Type: "function", FunctionCall: &llms.FunctionCall{Name: "lookup", Arguments: `{}`},
	}}}
	result := llms.MessageContent{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{
		llms.ToolCallResponse{ToolCallID: "c1", Name: "lookup", Content: "found"},
	}}

	for name, tc := range map[string]struct {
		history []llms.MessageContent
		want    []string
	}{
		"an unsigned thought": {
			[]llms.MessageContent{first, thought(&reasoning.ContentReasoning{Content: "The user wants a greeting."}), second},
			[]string{"user text text"},
		},
		"a thought Claude signed": {
			[]llms.MessageContent{
				first, thought((&reasoning.ContentReasoning{Signature: []byte("sig")}).WrittenBy("claude-opus-5-5")), second,
			},
			[]string{"user text text"},
		},
		"an empty text": {
			[]llms.MessageContent{first, llms.TextParts(llms.ChatMessageTypeAI, ""), second}, []string{"user text text"},
		},
		"after a tool result": {
			[]llms.MessageContent{first, call, result, {Role: llms.ChatMessageTypeAI}, second},
			[]string{"user text", "model functionCall", "user functionResponse text"},
		},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			for _, model := range []string{"gemini-2.5-flash", "gemini-3.8-flash"} {
				rt := &captureTransport{resp: `{"candidates":[{"content":{"role":"model","parts":[{"text":"bye"}]},` +
					`"finishReason":"STOP"}],"usageMetadata":{}}`}
				llm, err := New(t.Context(), WithAPIKey("unit-test-key"), WithDefaultModel(model),
					WithHTTPClient(&http.Client{Transport: rt}))
				require.NoError(t, err)

				_, err = llm.GenerateContent(t.Context(), tc.history)
				require.NoError(t, err, model)

				var sent struct {
					Contents []struct {
						Role  string           `json:"role"`
						Parts []map[string]any `json:"parts"`
					} `json:"contents"`
				}
				require.NoError(t, json.Unmarshal(rt.body, &sent), model)
				turns := make([]string, 0, len(sent.Contents))
				for _, content := range sent.Contents {
					turn := content.Role
					for _, part := range content.Parts {
						for _, kind := range []string{"text", "functionCall", "functionResponse"} {
							if part[kind] != nil {
								turn += " " + kind
							}
						}
					}
					turns = append(turns, turn)
				}
				assert.Equal(t, tc.want, turns, model)
			}
		})
	}
}
