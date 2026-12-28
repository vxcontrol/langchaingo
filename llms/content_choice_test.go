package llms_test

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

func TestASavedAnswerReadsBackWithItsParts(t *testing.T) {
	t.Parallel()

	call := llms.ToolCall{ID: "call_1", Type: "function", FunctionCall: &llms.FunctionCall{Name: "terminal", Arguments: `{"input":"id"}`}}
	for name, choice := range map[string]*llms.ContentChoice{
		"in the vendor's order": {Content: "I look.", StopReason: "tool_use", ToolCalls: []llms.ToolCall{call}, Parts: []llms.ContentPart{
			llms.TextContent{Text: "I look.", Reasoning: &reasoning.ContentReasoning{Content: "why", Signature: []byte("sig")}}, call,
		}},
		"without parts": {Content: "kestrel", StopReason: "stop", Truncated: true},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			raw, err := json.Marshal(&llms.ContentResponse{Choices: []*llms.ContentChoice{choice}})
			require.NoError(t, err)
			var loaded llms.ContentResponse
			require.NoError(t, json.Unmarshal(raw, &loaded))
			assert.Equal(t, choice, loaded.Choices[0])
			assert.Equal(t, choice.Message(), loaded.Choices[0].Message())
		})
	}
}

func TestASinglePromptReturnsTheCutAnswerBesideItsError(t *testing.T) {
	t.Parallel()

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"id":"1","object":"chat.completion","choices":[{"index":0,"finish_reason":"length","message":{"role":"assistant","content":"Once upon"}}],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}`)
	}))
	defer server.Close()

	answer, err := llms.GenerateFromSinglePrompt(t.Context(), errorDoors["openai"].open(t, server.URL), "a story", llms.WithFailOnTruncation())
	require.True(t, llms.IsTruncatedError(err), "%v", err)
	assert.Equal(t, "Once upon", answer)
}

func TestClaudesStreamTellsTheHourLongCacheWrites(t *testing.T) {
	t.Parallel()

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, `data: {"type":"message_start","message":{"id":"1","role":"assistant","content":[],"usage":{"input_tokens":3,"cache_creation_input_tokens":9300,"cache_creation":{"ephemeral_5m_input_tokens":65,"ephemeral_1h_input_tokens":9235},"output_tokens":1}}}

data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}

data: {"type":"content_block_stop","index":0}

data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}

data: {"type":"message_stop"}

`)
	}))
	defer server.Close()

	resp, err := errorDoors["anthropic"].open(t, server.URL).GenerateContent(t.Context(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, silentStream())
	require.NoError(t, err)
	info := resp.Choices[0].GenerationInfo
	assert.Equal(t, 9300, info["CacheCreationInputTokens"])
	assert.Equal(t, 65, info["CacheCreationEphemeral5mInputTokens"])
	assert.Equal(t, 9235, info["CacheCreationEphemeral1hInputTokens"])
}

func TestAHistoryWithoutReasoningKeepsEverythingElse(t *testing.T) {
	t.Parallel()

	thought := &reasoning.ContentReasoning{Content: "why", Signature: []byte("sig")}
	call := llms.ToolCall{ID: "call_1", FunctionCall: &llms.FunctionCall{Name: "terminal", Arguments: `{}`}, Reasoning: thought}
	history := []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "look"),
		{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{llms.TextContent{Text: "I look.", Reasoning: thought}, call}},
		{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{llms.CachedContent{ContentPart: llms.TextContent{Text: "Kept.", Reasoning: thought}}}},
	}

	plain := call
	plain.Reasoning = nil
	assert.Equal(t, []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "look"),
		{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{llms.TextPart("I look."), plain}},
		{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{llms.CachedContent{ContentPart: llms.TextPart("Kept.")}}},
	}, llms.WithoutReasoning(history))
	assert.Equal(t, call, history[1].Parts[1], "the caller's history stays as it is")
}
