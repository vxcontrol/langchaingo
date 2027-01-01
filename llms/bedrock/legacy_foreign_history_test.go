package bedrock_test

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/bedrock"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

func invokedClaudeTurns(t *testing.T, history ...llms.MessageContent) [][]any {
	t.Helper()

	llm, sent := legacyLLMCapturing(t, `{"type":"message","role":"assistant","content":[{"type":"text","text":"ok"}],`+
		`"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`, bedrock.WithModel(converseClaude))
	_, err := llm.GenerateContent(t.Context(), history, llms.WithTools(lookupTools()))
	require.NoError(t, err)

	var payload struct {
		Messages []struct {
			Role    string `json:"role"`
			Content []struct {
				Text      string `json:"text"`
				Thinking  string `json:"thinking"`
				ID        string `json:"id"`
				ToolUseID string `json:"tool_use_id"`
			} `json:"content"`
		} `json:"messages"`
	}
	require.NoError(t, json.Unmarshal([]byte(*sent), &payload))
	turns := make([][]any, 0, len(payload.Messages))
	for _, message := range payload.Messages {
		turn := []any{message.Role}
		for _, block := range message.Content {
			turn = append(turn, block.Text+block.Thinking+block.ID+block.ToolUseID)
		}
		turns = append(turns, turn)
	}
	return turns
}

func TestClaudeOnInvokeModelGetsBackOnlyTheThinkingItCanVerify(t *testing.T) {
	t.Parallel()

	plan := reasoning.ContentReasoning{Content: "plan"}
	signed := reasoning.ContentReasoning{Content: "plan", Signature: []byte("sig")}
	first, second := llms.TextParts(llms.ChatMessageTypeHuman, "first"), llms.TextParts(llms.ChatMessageTypeHuman, "second")
	kept := [][]any{{"user", "first"}, {"assistant", "plan", "answer"}, {"user", "second"}}
	dropped := [][]any{{"user", "first"}, {"assistant", "answer"}, {"user", "second"}}

	for name, tc := range map[string]struct {
		answer  string
		thought reasoning.ContentReasoning
		writer  string
		want    [][]any
	}{
		"its own":                                 {"answer", signed, "claude-opus-4-8", kept},
		"signed by nobody known":                  {"answer", signed, "", kept},
		"signed by another vendor":                {"answer", signed, "gemini-2.5-pro", dropped},
		"unsigned, of another vendor":             {"answer", plan, "deepseek-v4-flash", dropped},
		"unsigned, of nobody known":               {"answer", plan, "", dropped},
		"another vendor's, beside a blank answer": {"\n\n", plan, "deepseek-v4-flash", [][]any{{"user", "first", "second"}}},
		"another vendor's, without an answer":     {"", plan, "deepseek-v4-flash", [][]any{{"user", "first", "second"}}},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			turn := llms.MessageContent{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{
				llms.TextPartWithReasoning(tc.answer, (&tc.thought).WrittenBy(tc.writer)),
			}}
			require.Equal(t, tc.want, invokedClaudeTurns(t, first, turn, second))
		})
	}
}

func TestInvokeModelWritesTheCallIDsOfAnotherVendorInTheLettersClaudeTakes(t *testing.T) {
	t.Parallel()

	for id, want := range map[string]string{
		"functions.lookup:0": "functions_lookup_0_f70e5c75",
		"toolu_01A-b":        "toolu_01A-b",
	} {
		history := append([]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "look it up")}, callAndResult(id)...)
		require.Equal(t, [][]any{{"user", "look it up"}, {"assistant", want}, {"user", want}}, invokedClaudeTurns(t, history...))
	}
}
