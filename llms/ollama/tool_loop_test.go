package ollama

import (
	"encoding/json"
	"io"
	"net/http"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

func sentMessages(t *testing.T, history []llms.MessageContent) string {
	t.Helper()

	var sent struct {
		Messages json.RawMessage `json:"messages"`
	}
	rt := showRoundTripper(func(req *http.Request) (*http.Response, error) {
		body, _ := io.ReadAll(req.Body)
		if err := json.Unmarshal(body, &sent); err != nil {
			return nil, err
		}
		return showHTTPResponse(http.StatusOK, "application/x-ndjson",
			`{"model":"m","message":{"role":"assistant","content":"ok"},"done":true,"done_reason":"stop"}`+"\n"), nil
	})
	llm, err := New(WithServerURL("http://ollama.test"), WithModel("m"), WithHTTPClient(&http.Client{Transport: rt}))
	require.NoError(t, err)
	_, err = llm.GenerateContent(t.Context(), history)
	require.NoError(t, err)
	return string(sent.Messages)
}

func TestAToolLoopGoesBackToOllamaWithItsThinkingAndEveryNamedResult(t *testing.T) {
	t.Parallel()

	call := func(index int, name string) llms.ToolCall {
		return llms.ToolCall{
			ID: makeToolCallID(index, name), Type: "function",
			FunctionCall: &llms.FunctionCall{Name: name, Arguments: `{"city":"Paris"}`},
		}
	}
	assert.JSONEq(t, `[
		{"role":"user","content":"What should I wear in Paris?"},
		{"role":"assistant","content":"Looking.","thinking":"I need the weather first.","tool_calls":[
			{"function":{"index":0,"name":"getTemperature","arguments":{"city":"Paris"}}},
			{"function":{"index":1,"name":"getConditions","arguments":{"city":"Paris"}}}]},
		{"role":"tool","content":"22°C","tool_name":"getTemperature"},
		{"role":"tool","content":"Sunny","tool_name":"getConditions"}
	]`, sentMessages(t, []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "What should I wear in Paris?"),
		{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{
			llms.TextPartWithReasoning("Looking.", &reasoning.ContentReasoning{Content: "I need the weather first."}),
			call(0, "getTemperature"),
			call(1, "getConditions"),
		}},
		{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{
			llms.ToolCallResponse{ToolCallID: makeToolCallID(0, "getTemperature"), Name: "getTemperature", Content: "22°C"},
			llms.ToolCallResponse{ToolCallID: makeToolCallID(1, "getConditions"), Name: "getConditions", Content: "Sunny"},
		}},
	}))
}

func TestAFinishedAnswerGoesBackToOllamaWithoutItsThinking(t *testing.T) {
	t.Parallel()

	assert.JSONEq(t, `[
		{"role":"user","content":"hi"},
		{"role":"assistant","content":"hello"},
		{"role":"user","content":"how are you?"}
	]`, sentMessages(t, []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "hi"),
		{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{
			llms.TextPartWithReasoning("hello", &reasoning.ContentReasoning{Content: "A greeting."}),
		}},
		llms.TextParts(llms.ChatMessageTypeHuman, "how are you?"),
	}))
}

func TestAnImageBesideAToolResultTravelsInItsMessage(t *testing.T) {
	t.Parallel()

	assert.JSONEq(t, `[{"role":"tool","content":"captured","tool_name":"screenshot","images":["UE5H"]}]`,
		sentMessages(t, []llms.MessageContent{{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{
			llms.TextPart(""),
			llms.ToolCallResponse{ToolCallID: "call_1", Name: "screenshot", Content: "captured"},
			llms.BinaryPart("image/png", []byte("PNG")),
		}}}))
}
