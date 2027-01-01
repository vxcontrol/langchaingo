package openai

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
)

func TestACallIDOfAnotherVendorIsSpelledForClaudesOwnAddress(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct{ baseURL, model, id, want string }{
		{"https://api.anthropic.com/v1", "claude-haiku-4-5", "functions.lookup:0", "functions_lookup_0_f70e5c75"},
		{"https://api.anthropic.com/v1", "claude-haiku-4-5", "toolu_01A-b", "toolu_01A-b"},
		{gatewayBaseURL, "anthropic/claude-haiku-4-5", "functions.lookup:0", "functions.lookup:0"},
		{"https://api.moonshot.ai/v1", "kimi-k3", "functions.lookup:0", "functions.lookup:0"},
	} {
		doer := &bodyDoer{}
		_, err := newUnitLLM(t, WithBaseURL(tc.baseURL), WithModel(tc.model), WithHTTPClient(doer)).GenerateContent(t.Context(), []llms.MessageContent{
			llms.TextParts(llms.ChatMessageTypeHuman, "look it up"),
			{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{
				llms.ToolCall{ID: tc.id, Type: "function", FunctionCall: &llms.FunctionCall{Name: "lookup", Arguments: "{}"}},
			}},
			{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{
				llms.ToolCallResponse{ToolCallID: tc.id, Name: "lookup", Content: "found"},
			}},
		})
		require.NoError(t, err)

		var sent struct {
			Messages []struct {
				ToolCalls []struct {
					ID string `json:"id"`
				} `json:"tool_calls"`
				ToolCallID string `json:"tool_call_id"`
			} `json:"messages"`
		}
		require.NoError(t, json.Unmarshal(doer.body, &sent))
		assert.Equal(t, tc.want, sent.Messages[1].ToolCalls[0].ID, tc.baseURL)
		assert.Equal(t, tc.want, sent.Messages[2].ToolCallID, tc.baseURL)
	}
}
