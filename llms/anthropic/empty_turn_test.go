package anthropic_test

import (
	"cmp"
	"encoding/json"
	"net/http"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/anthropic"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

var geminisThinking = llms.MessageContent{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{
	llms.TextPartWithReasoning("",
		(&reasoning.ContentReasoning{Content: "plan", Signature: []byte("sig")}).WrittenBy("gemini-3-pro-preview")),
}}

func TestAnAssistantTurnWithNothingClaudeTakesIsLeftOut(t *testing.T) {
	t.Parallel()

	first := llms.TextParts(llms.ChatMessageTypeHuman, "first")
	second := llms.TextParts(llms.ChatMessageTypeHuman, "second")
	call := llms.MessageContent{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{
		llms.ToolCall{ID: "a", Type: "function", FunctionCall: &llms.FunctionCall{Name: "lookup", Arguments: "{}"}},
	}}
	result := llms.MessageContent{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{
		llms.ToolCallResponse{ToolCallID: "a", Name: "lookup", Content: "found"},
	}}
	rule := llms.TextParts(llms.ChatMessageTypeSystem, "rule")

	for name, tc := range map[string]struct {
		history []llms.MessageContent
		want    [][]any
	}{
		"another vendor's thinking": {[]llms.MessageContent{first, geminisThinking, second}, [][]any{{"user", "first", "second"}}},
		"an empty text": {
			[]llms.MessageContent{first, llms.TextParts(llms.ChatMessageTypeAI, ""), second}, [][]any{{"user", "first", "second"}},
		},
		"a blank text": {
			[]llms.MessageContent{first, llms.TextParts(llms.ChatMessageTypeAI, "\n\n"), second}, [][]any{{"user", "first", "second"}},
		},
		"a blank text beside a call": {
			[]llms.MessageContent{first, {Role: llms.ChatMessageTypeAI, Parts: append([]llms.ContentPart{llms.TextPart("\n\n")}, call.Parts...)}, result},
			[][]any{{"user", "first"}, {"assistant", "\n\n", "a"}, {"user", "a"}},
		},
		"no parts, then a system message": {
			[]llms.MessageContent{first, {Role: llms.ChatMessageTypeAI}, rule, second}, [][]any{{"user", "first", "second"}},
		},
		"after a tool result": {
			[]llms.MessageContent{first, call, result, geminisThinking, second},
			[][]any{{"user", "first"}, {"assistant", "a"}, {"user", "a", "second"}},
		},
		"at the end": {[]llms.MessageContent{first, geminisThinking}, [][]any{{"user", "first"}}},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			for _, options := range [][]llms.CallOption{nil, {llms.WithStructuredOutput(llms.StructuredOutputConfig{
				Name: "s", Schema: json.RawMessage(`{"type":"object","additionalProperties":false}`),
			})}} {
				doer := &messageDoer{answer: messageWith(`{"type":"text","text":"{}"}`)}
				llm, err := anthropic.New(anthropic.WithToken("k"), anthropic.WithHTTPClient(doer), anthropic.WithModel("claude-sonnet-5"))
				require.NoError(t, err)
				_, err = llm.GenerateContent(t.Context(), tc.history, options...)
				require.NoError(t, err)

				var payload struct {
					Messages []struct {
						Role    string           `json:"role"`
						Content []map[string]any `json:"content"`
					} `json:"messages"`
				}
				require.NoError(t, json.Unmarshal(doer.body, &payload))
				sent := make([][]any, 0, len(payload.Messages))
				for _, message := range payload.Messages {
					blocks := append(make([]any, 0, 1+len(message.Content)), message.Role)
					for _, block := range message.Content {
						blocks = append(blocks, cmp.Or(block["tool_use_id"], block["id"], block["text"]))
					}
					sent = append(sent, blocks)
				}
				require.Equal(t, tc.want, sent)
			}
		})
	}
}

func TestARefusalAfterALeftOutTurnNamesTheCallersMessage(t *testing.T) {
	t.Parallel()

	_, err := refusingLLM(t, http.StatusBadRequest, refusal(t, "messages.1.content.0: Invalid `signature` in `thinking` block")).
		GenerateContent(t.Context(), append([]llms.MessageContent{
			llms.TextParts(llms.ChatMessageTypeHuman, "hi"), geminisThinking,
		}, toolLoop()...))

	var rejected *llms.ErrHistoryRejected
	require.ErrorAs(t, err, &rejected)
	require.Equal(t, 4, rejected.Message, "Claude counts the two user turns around the left-out one as one message")
}
