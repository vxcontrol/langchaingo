package anthropic_test

import (
	"cmp"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/anthropic"
)

func TestEveryToolResultOfOneMessageReachesTheVendor(t *testing.T) {
	t.Parallel()

	canned := &cannedMessages{responses: []string{messageWith(`{"type":"text","text":"ok"}`)}}
	_, err := canned.serve(t).GenerateContent(context.Background(), []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "look both up"),
		{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{
			llms.ToolCall{ID: "a", Type: "function", FunctionCall: &llms.FunctionCall{Name: "lookup", Arguments: "{}"}},
			llms.ToolCall{ID: "b", Type: "function", FunctionCall: &llms.FunctionCall{Name: "lookup", Arguments: "{}"}},
		}},
		{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{
			llms.ToolCallResponse{ToolCallID: "a", Name: "lookup", Content: "1"},
			llms.ToolCallResponse{ToolCallID: "b", Name: "lookup", Content: "2"},
		}},
	}, llms.WithTools([]llms.Tool{lookupTool()}))
	require.NoError(t, err)

	var payload struct {
		Messages []struct {
			Role    string           `json:"role"`
			Content []map[string]any `json:"content"`
		} `json:"messages"`
	}
	require.NoError(t, json.Unmarshal(canned.requests[0], &payload))
	last := payload.Messages[len(payload.Messages)-1]
	ids := make([]any, 0, len(last.Content))
	for _, block := range last.Content {
		ids = append(ids, block["tool_use_id"])
	}
	assert.Equal(t, "user", last.Role)
	assert.Equal(t, []any{"a", "b"}, ids)
}

func TestAToolMessageWithANonResultPartIsRefusedBeforeTheRequest(t *testing.T) {
	t.Parallel()

	canned := &cannedMessages{responses: []string{messageWith(`{"type":"text","text":"ok"}`)}}
	_, err := canned.serve(t).GenerateContent(context.Background(), []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "look it up"),
		{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{
			llms.ToolCall{ID: "a", Type: "function", FunctionCall: &llms.FunctionCall{Name: "lookup", Arguments: "{}"}},
		}},
		{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{
			llms.ToolCallResponse{ToolCallID: "a", Name: "lookup", Content: "1"},
			llms.ToolCall{ID: "b", Type: "function", FunctionCall: &llms.FunctionCall{Name: "lookup", Arguments: "{}"}},
		}},
	}, llms.WithTools([]llms.Tool{lookupTool()}))

	require.ErrorIs(t, err, anthropic.ErrInvalidContentType)
	assert.Empty(t, canned.requests, "the refusal comes before the request")
}

func TestResultsOfOneTurnShareAUserMessageAheadOfItsText(t *testing.T) {
	t.Parallel()

	result := func(id string, parts ...llms.ContentPart) llms.MessageContent {
		return llms.MessageContent{Role: llms.ChatMessageTypeTool, Parts: append([]llms.ContentPart{
			llms.ToolCallResponse{ToolCallID: id, Name: "lookup", Content: id},
		}, parts...)}
	}
	call := func(id string) llms.ToolCall {
		return llms.ToolCall{ID: id, Type: "function", FunctionCall: &llms.FunctionCall{Name: "lookup", Arguments: "{}"}}
	}
	canned := &cannedMessages{responses: []string{messageWith(`{"type":"text","text":"ok"}`)}}
	_, err := canned.serve(t).GenerateContent(t.Context(), []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "look them up"),
		{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{call("a"), call("b"), call("c")}},
		result("a", llms.TextPart("note")),
		result("b"),
		llms.TextParts(llms.ChatMessageTypeSystem, "rule"),
		result("c"),
		{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{call("d")}},
		result("d"),
	}, llms.WithTools([]llms.Tool{lookupTool()}))
	require.NoError(t, err)

	var payload struct {
		Messages []struct {
			Role    string           `json:"role"`
			Content []map[string]any `json:"content"`
		} `json:"messages"`
	}
	require.NoError(t, json.Unmarshal(canned.requests[0], &payload))
	sent := make([][]any, 0, len(payload.Messages))
	for _, message := range payload.Messages {
		blocks := append(make([]any, 0, 1+len(message.Content)), message.Role)
		for _, block := range message.Content {
			blocks = append(blocks, cmp.Or(block["tool_use_id"], block["id"], block["text"]))
		}
		sent = append(sent, blocks)
	}
	assert.Equal(t, [][]any{
		{"user", "look them up"},
		{"assistant", "a", "b", "c"},
		{"user", "a", "b", "c", "note"},
		{"assistant", "d"},
		{"user", "d"},
	}, sent)
}

func TestARefusalAfterJoinedResultsNamesTheCallersMessage(t *testing.T) {
	t.Parallel()

	call := func(id string) llms.ContentPart {
		return llms.ToolCall{ID: id, Type: "function", FunctionCall: &llms.FunctionCall{Name: "lookup", Arguments: "{}"}}
	}
	result := func(id string) llms.MessageContent {
		return llms.MessageContent{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{
			llms.ToolCallResponse{ToolCallID: id, Name: "lookup", Content: id},
		}}
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"type":"error","error":{"type":"invalid_request_error",` +
			`"message":"messages.3.content.0: Invalid ` + "`signature` in `thinking`" + ` block"}}`))
	}))
	t.Cleanup(srv.Close)
	llm, err := anthropic.New(anthropic.WithToken("k"), anthropic.WithBaseURL(srv.URL), anthropic.WithModel("claude-opus-5-5"))
	require.NoError(t, err)

	_, err = llm.GenerateContent(t.Context(), []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "look both up"),
		{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{call("a"), call("b")}},
		result("a"),
		result("b"),
		{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{call("c")}},
		result("c"),
	}, llms.WithTools([]llms.Tool{lookupTool()}))

	var rejected *llms.ErrHistoryRejected
	require.ErrorAs(t, err, &rejected)
	assert.Equal(t, 4, rejected.Message)
}
