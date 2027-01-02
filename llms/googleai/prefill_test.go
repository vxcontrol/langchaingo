package googleai

import (
	"encoding/json"
	"errors"
	"net/http"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

func sendConversation(
	t *testing.T, defaultModel string, messages []llms.MessageContent, opts ...llms.CallOption,
) ([]string, error) {
	t.Helper()

	rt := &captureTransport{resp: `{"candidates":[{"content":{"role":"model","parts":[{"text":"hi"}]},` +
		`"finishReason":"STOP"}],"usageMetadata":{}}`}
	llm, err := New(t.Context(), WithAPIKey("unit-test-key"), WithDefaultModel(defaultModel),
		WithHTTPClient(&http.Client{Transport: rt}))
	require.NoError(t, err)

	_, err = llm.GenerateContent(t.Context(), messages, opts...)
	if rt.body == nil {
		return nil, err
	}
	var sent struct {
		Contents []struct {
			Role string `json:"role"`
		} `json:"contents"`
	}
	require.NoError(t, json.Unmarshal(rt.body, &sent))
	roles := make([]string, 0, len(sent.Contents))
	for _, content := range sent.Contents {
		roles = append(roles, content.Role)
	}
	return roles, err
}

func TestAConversationEndingOnTheModelIsRefusedWhereGeminiRejectsIt(t *testing.T) {
	t.Parallel()

	human := llms.TextParts(llms.ChatMessageTypeHuman, "finish this")
	answer := llms.TextParts(llms.ChatMessageTypeAI, "the answer is")
	endingOnTheModel := []llms.MessageContent{human, answer}

	refused := func(t *testing.T, label string, roles []string, err error) {
		t.Helper()
		var refusal *reasoning.ErrAssistantPrefillUnsupported
		assert.True(t, errors.As(err, &refusal), "%s: got %v", label, err)
		assert.Nil(t, roles, "%s: the refusal must come before the network", label)
	}

	for _, model := range []string{
		"gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.8-pro-preview",
		"gemini-4-flash", "models/gemini-3.7-flash", "gemini-flash-latest",
	} {
		roles, err := sendConversation(t, model, endingOnTheModel)
		refused(t, model, roles, err)
	}

	roles, err := sendConversation(t, "gemini-2.5-flash", endingOnTheModel, llms.WithModel("gemini-3.7-flash"))
	refused(t, "a per-call model over the client's default", roles, err)

	for name, messages := range map[string][]llms.MessageContent{
		"a system message after the answer": {human, answer, llms.TextParts(llms.ChatMessageTypeSystem, "be brief")},
		"an empty turn after the answer":    {human, answer, llms.TextParts(llms.ChatMessageTypeHuman, "")},
	} {
		roles, err := sendConversation(t, "gemini-3.8-flash", messages)
		refused(t, name, roles, err)
	}

	for _, model := range []string{
		"gemini-3.5-flash", "gemini-3-pro", "gemini-2.5-flash", "gemini-pro-latest",
		"gemini-2.5-flash-native-audio-latest",
	} {
		roles, err := sendConversation(t, model, endingOnTheModel)
		require.NoError(t, err, model)
		assert.Equal(t, []string{"user", "model"}, roles, model)
	}

	withAnImage := llms.MessageContent{Role: llms.ChatMessageTypeHuman, Parts: []llms.ContentPart{
		llms.TextContent{Text: "what is this?"}, llms.ImageURLContent{URL: "http://127.0.0.1:1/gone.png"},
	}}
	roles, err = sendConversation(t, "gemini-3.8-flash", []llms.MessageContent{withAnImage, answer})
	refused(t, "an image in the history is not fetched before the refusal", roles, err)

	roles, err = sendConversation(t, "gemini-3.8-flash",
		[]llms.MessageContent{human, llms.TextParts(llms.ChatMessageTypeAI, "")})
	require.NoError(t, err, "a model turn with nothing in it is not the last non-empty turn")
	assert.Equal(t, []string{"user"}, roles)

	for name, thought := range map[string]*reasoning.ContentReasoning{
		"without a signature": {Content: "thinking"},
		"signed by Claude":    (&reasoning.ContentReasoning{Content: "thinking", Signature: []byte("sig")}).WrittenBy("claude-opus-5-5"),
	} {
		roles, err = sendConversation(t, "gemini-3.8-flash", []llms.MessageContent{
			human, {Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{llms.TextPartWithReasoning("", thought)}},
		})
		require.NoError(t, err, "a thought %s sends nothing, so the turn is empty", name)
		assert.Equal(t, []string{"user"}, roles, name)
	}
}

func TestAModelTurnOfAToolCallOrASignedThoughtIsNotEmpty(t *testing.T) {
	t.Parallel()

	human := llms.TextParts(llms.ChatMessageTypeHuman, "look it up")
	call := llms.MessageContent{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{llms.ToolCall{
		ID: "call-1", Type: "function", FunctionCall: &llms.FunctionCall{Name: "lookup", Arguments: `{}`},
	}}}
	signedThought := llms.MessageContent{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{
		llms.TextContent{Reasoning: &reasoning.ContentReasoning{Signature: []byte("signature")}},
	}}

	for name, last := range map[string]llms.MessageContent{"a tool call": call, "a signed thought": signedThought} {
		roles, err := sendConversation(t, "gemini-3.8-flash", []llms.MessageContent{human, last})
		var refusal *reasoning.ErrAssistantPrefillUnsupported
		assert.True(t, errors.As(err, &refusal), "%s: got %v", name, err)
		assert.Nil(t, roles, name)
	}

	result := llms.MessageContent{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{
		llms.ToolCallResponse{ToolCallID: "call-1", Name: "lookup", Content: "found"},
	}}
	roles, err := sendConversation(t, "gemini-3.8-flash", []llms.MessageContent{human, call, result})
	require.NoError(t, err, "a tool result after the call is the user's turn")
	assert.Equal(t, []string{"user", "model", "user"}, roles)
}
