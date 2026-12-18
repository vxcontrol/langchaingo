package anthropic_test

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/anthropic"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

func weatherTool() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        "get_weather",
			Description: "weather",
			Parameters:  map[string]any{"type": "object", "properties": map[string]any{}},
		},
	}
}

func TestToolChoiceReachesTheWireInTheMessagesSpelling(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		name   string
		choice any
		want   map[string]any
	}{
		{
			"named in the Anthropic spelling",
			llms.ToolChoice{Type: "tool", Function: &llms.FunctionReference{Name: "get_weather"}},
			map[string]any{"type": "tool", "name": "get_weather"},
		},
		{
			"named as a raw map",
			map[string]any{"type": "tool", "name": "get_weather"},
			map[string]any{"type": "tool", "name": "get_weather"},
		},
		{
			"named in the OpenAI spelling",
			llms.ToolChoice{Type: "function", Function: &llms.FunctionReference{Name: "get_weather"}},
			map[string]any{"type": "tool", "name": "get_weather"},
		},
		{
			"any tool",
			llms.ToolChoice{Type: "any"},
			map[string]any{"type": "any"},
		},
		{
			"required, the OpenAI spelling of any tool",
			"required",
			map[string]any{"type": "any"},
		},
		{
			"named, one call per turn",
			map[string]any{"type": "tool", "name": "get_weather", "disable_parallel_tool_use": true},
			map[string]any{"type": "tool", "name": "get_weather", "disable_parallel_tool_use": true},
		},
		{
			"any tool, one call per turn",
			map[string]any{"type": "any", "disable_parallel_tool_use": true},
			map[string]any{"type": "any", "disable_parallel_tool_use": true},
		},
		{
			"any tool, one call per turn, as raw JSON",
			json.RawMessage(`{"type":"any","disable_parallel_tool_use":true}`),
			map[string]any{"type": "any", "disable_parallel_tool_use": true},
		},
		{
			"named, one call per turn, as raw JSON",
			json.RawMessage(`{"type":"tool","name":"get_weather","disable_parallel_tool_use":true}`),
			map[string]any{"type": "tool", "name": "get_weather", "disable_parallel_tool_use": true},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			payload, _ := captureMessagesRequest(t,
				llms.WithTools([]llms.Tool{weatherTool()}),
				llms.WithToolChoice(tc.choice),
				llms.WithMaxTokens(64))

			assert.Equal(t, tc.want, payload["tool_choice"])
		})
	}
}

func TestAChoiceTheModelOwnsReachesTheWireAsAnObject(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		name   string
		choice any
		want   map[string]any
	}{
		{"auto as a raw map", map[string]any{"type": "auto"}, map[string]any{"type": "auto"}},
		{
			"auto, one call per turn",
			map[string]any{"type": "auto", "disable_parallel_tool_use": true},
			map[string]any{"type": "auto", "disable_parallel_tool_use": true},
		},
		{"auto as a bare string", "auto", map[string]any{"type": "auto"}},
		{"auto as a struct", llms.ToolChoice{Type: "auto"}, map[string]any{"type": "auto"}},
		{"none as a bare string", "none", map[string]any{"type": "none"}},
		{"none as a struct", llms.ToolChoice{Type: "none"}, map[string]any{"type": "none"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			payload, _ := captureMessagesRequest(t,
				llms.WithTools([]llms.Tool{weatherTool()}),
				llms.WithToolChoice(tc.choice),
				llms.WithMaxTokens(64))

			assert.Equal(t, tc.want, payload["tool_choice"])
		})
	}
}

func TestNoToolChoiceSendsNoField(t *testing.T) {
	t.Parallel()

	payload, _ := captureMessagesRequest(t,
		llms.WithTools([]llms.Tool{weatherTool()}), llms.WithMaxTokens(64))

	_, present := payload["tool_choice"]
	assert.False(t, present)
}

func TestAFinishedTurnWithNoBlockIsAnAnswer(t *testing.T) {
	t.Parallel()

	tool := llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        "get_weather",
			Description: "weather",
			Parameters:  map[string]any{"type": "object", "properties": map[string]any{}},
		},
	}

	answer := func(t *testing.T, body string) (*llms.ContentResponse, error) {
		t.Helper()
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, body)
		}))
		t.Cleanup(srv.Close)

		llm, err := anthropic.New(anthropic.WithToken("test-key"),
			anthropic.WithBaseURL(srv.URL), anthropic.WithModel("claude-haiku-4-5"))
		require.NoError(t, err)

		return llm.GenerateContent(context.Background(),
			[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
			llms.WithTools([]llms.Tool{tool}),
			llms.WithToolChoice("none"),
			llms.WithMaxTokens(512))
	}

	t.Run("no block but a stop reason answers", func(t *testing.T) {
		t.Parallel()

		resp, err := answer(t, `{"id":"msg_1","type":"message","role":"assistant",
			"model":"claude-haiku-4-5","content":[],"stop_reason":"end_turn",
			"usage":{"input_tokens":550,"output_tokens":9}}`)

		require.NoError(t, err)
		require.Len(t, resp.Choices, 1)
		assert.Empty(t, resp.Choices[0].Content)
		assert.Equal(t, "end_turn", resp.Choices[0].StopReason)
		assert.Equal(t, 9, resp.Choices[0].GenerationInfo["CompletionTokens"])
	})

	t.Run("no block and no stop reason is still empty", func(t *testing.T) {
		t.Parallel()

		_, err := answer(t, `{"id":"msg_2","type":"message","role":"assistant",
			"model":"claude-haiku-4-5","content":[],"stop_reason":"",
			"usage":{"input_tokens":1,"output_tokens":0}}`)

		require.ErrorIs(t, err, anthropic.ErrEmptyResponse)
	})
}

func TestFableTakesAForcedToolChoiceWithoutThinking(t *testing.T) {
	t.Parallel()

	const reply = `{"id":"x","type":"message","role":"assistant","model":"m",` +
		`"content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn",` +
		`"usage":{"input_tokens":1,"output_tokens":1}}`

	var sent string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		sent = string(b)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, reply)
	}))
	t.Cleanup(srv.Close)

	llm, err := anthropic.New(anthropic.WithToken("test"), anthropic.WithBaseURL(srv.URL),
		anthropic.WithModel("claude-fable-5"))
	require.NoError(t, err)

	tool := llms.Tool{Type: "function", Function: &llms.FunctionDefinition{
		Name: "calc", Description: "multiply",
		Parameters: map[string]any{"type": "object", "properties": map[string]any{}},
	}}

	_, err = llm.GenerateContent(context.Background(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "17*23?")},
		llms.WithTools([]llms.Tool{tool}), llms.WithToolChoice("any"))
	require.NoError(t, err, "the vendor answers 200 with a tool call for any, auto and a named "+
		"tool on this model, so a local refusal would take away working behaviour")
	assert.Contains(t, sent, `"tool_choice":{"type":"any"}`)
}

func TestNoToolChoiceGoesOutWithoutTools(t *testing.T) {
	t.Parallel()

	for _, choice := range []any{"none", "auto", "required"} {
		p, _ := captureMessagesRequest(t,
			llms.WithModel("claude-sonnet-4-6"), llms.WithToolChoice(choice), llms.WithMaxTokens(64))
		_, sent := p["tool_choice"]
		assert.False(t, sent, "%v with no tools must not reach the wire", choice)
	}
}

func TestAForcedToolChoiceWithoutToolsIsReportedAsDropped(t *testing.T) {
	t.Parallel()

	named := llms.ToolChoice{Type: "function", Function: &llms.FunctionReference{Name: "lookup"}}
	for _, tc := range []struct {
		choice any
		asked  string
	}{
		{"required", "any"},
		{"any", "any"},
		{named, "lookup"},
	} {
		resp, body := generateForModelSending(t, "claude-sonnet-4-6", llms.WithToolChoice(tc.choice))
		require.NotContains(t, body, "tool_choice", "%v", tc.choice)
		reported := warningsFor(resp.Warnings, "WithToolChoice")
		require.Len(t, reported, 1, "%v: %v", tc.choice, resp.Warnings)
		require.Equal(t, llms.WarningDrop, reported[0].Kind)
		require.Equal(t, tc.asked, reported[0].Asked)
	}

	for _, choice := range []any{"auto", "none"} {
		resp, _ := generateForModelSending(t, "claude-sonnet-4-6", llms.WithToolChoice(choice))
		require.Empty(t, warningsFor(resp.Warnings, "WithToolChoice"), "%v: the vendor's default without tools", choice)
	}
}

func TestToolsOnlyInTheExtraBodyDoNotMakeAForcedChoiceRefused(t *testing.T) {
	t.Parallel()

	extraTools := llms.WithExtraBody(map[string]any{"tools": []any{
		map[string]any{"name": "lookup", "input_schema": map[string]any{"type": "object"}},
	}})
	resp, body := generateForModelSending(t, "claude-opus-5-5", extraTools, llms.WithToolChoice("required"))
	require.NotContains(t, body, "tools")
	require.NotContains(t, body, "tool_choice")
	byOption := warningsByOption(resp.Warnings)
	require.Contains(t, byOption, "WithExtraBody")
	require.Equal(t, llms.WarningDrop, byOption["WithToolChoice"].Kind)
}

func TestATextPartAfterAToolResultFollowsItOnTheWire(t *testing.T) {
	t.Parallel()

	var body []byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"m","type":"message","role":"assistant","model":"claude-opus-4-6",` +
			`"content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`))
	}))
	t.Cleanup(srv.Close)

	llm, err := anthropic.New(anthropic.WithToken("k"), anthropic.WithBaseURL(srv.URL),
		anthropic.WithModel("claude-opus-4-6"))
	require.NoError(t, err)

	history := []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "weather?"),
		{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{llms.ToolCall{
			ID: "t1", Type: "function",
			FunctionCall: &llms.FunctionCall{Name: "get_weather", Arguments: `{}`},
		}}},
		{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{
			llms.ToolCallResponse{ToolCallID: "t1", Name: "get_weather", Content: "sunny"},
			llms.TextContent{Text: "answer in one word"},
		}},
	}
	_, err = llm.GenerateContent(context.Background(), history, llms.WithMaxTokens(64))
	require.NoError(t, err)

	var payload struct {
		Messages []struct {
			Role    string           `json:"role"`
			Content []map[string]any `json:"content"`
		} `json:"messages"`
	}
	require.NoError(t, json.Unmarshal(body, &payload))
	last := payload.Messages[len(payload.Messages)-1]
	require.Len(t, last.Content, 2)
	assert.Equal(t, "tool_result", last.Content[0]["type"])
	assert.Equal(t, map[string]any{"type": "text", "text": "answer in one word"}, last.Content[1])
}

func TestAForcedChoiceOnOpus55IsRefusedBeforeTheRequest(t *testing.T) {
	t.Parallel()

	called := false
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		called = true
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(srv.Close)

	llm, err := anthropic.New(anthropic.WithToken("k"), anthropic.WithBaseURL(srv.URL),
		anthropic.WithModel("claude-opus-5-5"))
	require.NoError(t, err)

	tool := llms.Tool{Type: "function", Function: &llms.FunctionDefinition{
		Name: "get_weather", Parameters: map[string]any{"type": "object", "properties": map[string]any{}},
	}}
	_, err = llm.GenerateContent(context.Background(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
		llms.WithTools([]llms.Tool{tool}), llms.WithToolChoice("required"), llms.WithMaxTokens(64))

	var refused *reasoning.ErrForcedToolChoiceUnsupported
	require.ErrorAs(t, err, &refused)
	assert.False(t, called)
}

func TestAForcedChoiceOnFable52AndMythos52IsRefusedBeforeTheNetwork(t *testing.T) {
	t.Parallel()

	named := llms.ToolChoice{Type: "function", Function: &llms.FunctionReference{Name: "get_weather"}}
	for _, model := range []string{
		"claude-fable-5-2", "claude-mythos-5-2", "claude-fable-5.2", "claude-fable-5-2@20261109", "anthropic/claude-mythos-5-2",
	} {
		for _, tc := range []struct {
			choice any
			named  string
		}{
			{"required", "any"}, {llms.ToolChoice{Type: "any"}, "any"}, {named, "get_weather"},
		} {
			llm, requests := listedReleaseLLM(t, model)
			_, err := llm.GenerateContent(t.Context(),
				[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
				llms.WithTools([]llms.Tool{weatherTool()}), llms.WithToolChoice(tc.choice), llms.WithMaxTokens(64))

			var refused *reasoning.ErrForcedToolChoiceUnsupported
			require.ErrorAs(t, err, &refused, "%s with %v", model, tc.choice)
			require.Equal(t, tc.named, refused.Choice, model)
			require.Empty(t, *requests, "%s with %v: refused before the network", model, tc.choice)
		}
	}
}
