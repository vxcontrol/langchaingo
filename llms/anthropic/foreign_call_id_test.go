package anthropic_test

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/anthropic"
)

func TestACallIDOfAnotherVendorIsWrittenInTheLettersClaudeTakes(t *testing.T) {
	t.Parallel()

	for id, want := range map[string]string{
		"functions.lookup:0":       "functions_lookup_0_f70e5c75",
		"functions_lookup_0":       "functions_lookup_0",
		"call_1|fc_2":              "call_1_fc_2_4c8ac5e5",
		"toolu_01A-b":              "toolu_01A-b",
		"call_0123456789abcdef012": "call_0123456789abcdef012",
	} {
		doer := &messageDoer{answer: messageWith(`{"type":"text","text":"ok"}`)}
		llm, err := anthropic.New(anthropic.WithToken("k"), anthropic.WithHTTPClient(doer), anthropic.WithModel("claude-sonnet-5"))
		require.NoError(t, err)
		_, err = llm.GenerateContent(t.Context(), []llms.MessageContent{
			llms.TextParts(llms.ChatMessageTypeHuman, "hi"),
			{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{
				llms.ToolCall{ID: id, Type: "function", FunctionCall: &llms.FunctionCall{Name: "lookup", Arguments: "{}"}},
			}},
			{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{
				llms.ToolCallResponse{ToolCallID: id, Name: "lookup", Content: "found"},
			}},
		})
		require.NoError(t, err)

		var sent struct {
			Messages []struct {
				Content []struct {
					ID        string `json:"id"`
					ToolUseID string `json:"tool_use_id"`
				} `json:"content"`
			} `json:"messages"`
		}
		require.NoError(t, json.Unmarshal(doer.body, &sent))
		require.Equal(t, want, sent.Messages[1].Content[0].ID)
		require.Equal(t, want, sent.Messages[2].Content[0].ToolUseID)
	}
}
