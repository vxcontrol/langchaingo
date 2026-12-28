package openai

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/openai/internal/openaiclient"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

type responsesDoer struct {
	answer string
	body   []byte
	path   string
}

func (d *responsesDoer) Do(req *http.Request) (*http.Response, error) {
	d.body, _ = io.ReadAll(req.Body)
	d.path = req.URL.Path
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"application/json"}},
		Body:       io.NopCloser(strings.NewReader(d.answer)),
	}, nil
}

func routedCall(t *testing.T, baseURL, model string, opts ...llms.CallOption) (string, map[string]any) {
	t.Helper()

	doer := &bodyDoer{}
	llm := newUnitLLM(t, WithBaseURL(baseURL), WithModel(model), WithHTTPClient(doer))
	_, err := llm.GenerateContent(context.Background(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "look it up")}, opts...)
	require.NoError(t, err, "%s on %s", model, baseURL)
	var body map[string]any
	require.NoError(t, json.Unmarshal(doer.body, &body))
	return strings.TrimPrefix(doer.path, "/v1"), body
}

func TestResponsesTakesACallIDOfSixtyFourCharacters(t *testing.T) {
	t.Parallel()

	long := strings.Repeat("lookup-", 12)
	history := []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "scan"),
		{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{
			llms.ToolCall{ID: long, Type: "function", FunctionCall: &llms.FunctionCall{Name: "nmap", Arguments: `{}`}},
		}},
		{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{llms.ToolCallResponse{ToolCallID: long, Name: "nmap", Content: "22/tcp open"}}},
	}
	doer := &responsesDoer{answer: `{"id":"resp_1","status":"completed","output":[]}`}
	_, _ = newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(doer)).GenerateContent(t.Context(), history, lookupTool)
	require.Equal(t, "/v1/responses", doer.path)
	var sent struct {
		Input []struct {
			CallID string `json:"call_id"`
		} `json:"input"`
	}
	require.NoError(t, json.Unmarshal(doer.body, &sent))
	require.Len(t, sent.Input[1].CallID, 64)
	require.Equal(t, sent.Input[1].CallID, sent.Input[2].CallID)

	chat := &bodyDoer{}
	_, err := newUnitLLM(t, WithModel("gpt-4.1"), WithHTTPClient(chat)).GenerateContent(t.Context(), history, lookupTool)
	require.NoError(t, err)
	require.Equal(t, 2, strings.Count(string(chat.body), long), "Chat Completions takes it whole")
}

func TestOnlyWhatChatCompletionsCannotCarryGoesToOpenAIsResponses(t *testing.T) {
	t.Parallel()

	const openAI = "https://api.openai.com/v1"
	tools := llms.WithTools([]llms.Tool{astraTool()})
	high := llms.WithReasoning(llms.ReasoningHigh, 0)
	for name, tc := range map[string]struct {
		baseURL, model string
		opts           []llms.CallOption
		path           string
	}{
		"gpt-6-luna with tools":             {openAI, "gpt-6-luna", []llms.CallOption{tools}, "/responses"},
		"gpt-5.6-terra with tools":          {openAI, "gpt-5.6-terra", []llms.CallOption{tools}, "/responses"},
		"gpt-5.6-terra asked for reasoning": {openAI, "gpt-5.6-terra", []llms.CallOption{tools, high}, "/responses"},
		"gpt-5.6-terra without tools":       {openAI, "gpt-5.6-terra", nil, "/chat/completions"},
		"gpt-5.6-terra thinking off":        {openAI, "gpt-5.6-terra", []llms.CallOption{tools, llms.WithReasoningDisabled()}, "/chat/completions"},
		"gpt-5.6-terra at effort none": {openAI, "gpt-5.6-terra", []llms.CallOption{
			tools, llms.WithReasoning(llms.ReasoningEffort(reasoning.OpenAIDisableEffort), 0),
		}, "/chat/completions"},
		"gpt-5.4-mini with tools":          {openAI, "gpt-5.4-mini", []llms.CallOption{tools}, "/chat/completions"},
		"gpt-5.4-mini asked for reasoning": {openAI, "gpt-5.4-mini", []llms.CallOption{tools, high}, "/responses"},
		"gpt-5.5 asked for reasoning":      {openAI, "gpt-5.5", []llms.CallOption{tools, high}, "/responses"},
		"gpt-6-astra with tools":           {openAI, "gpt-6-astra", []llms.CallOption{tools}, "/responses"},
		"gpt-6-astra without tools":        {openAI, "gpt-6-astra", nil, "/chat/completions"},
		"gpt-4.1 with tools":               {openAI, "gpt-4.1", []llms.CallOption{tools}, "/chat/completions"},
		"a gateway":                        {"http://litellm.internal/v1", "gpt-5.6-terra", []llms.CallOption{tools}, "/chat/completions"},
		"OpenRouter":                       {"https://openrouter.ai/api/v1", "openai/gpt-5.6-terra", []llms.CallOption{tools}, "/chat/completions"},
		"Azure":                            {azureV1, "gpt-5.6-terra", []llms.CallOption{tools}, "/chat/completions"},
		"Azure asked for reasoning":        {azureV1, "gpt-5.6-terra", []llms.CallOption{tools, high}, "/responses"},
		"Azure given another maker's switch": {azureV1, "gpt-5.6-terra", []llms.CallOption{
			tools, llms.WithExtraBody(map[string]any{"enable_thinking": true}),
		}, "/chat/completions"},
		"gpt-5.5 with tools": {openAI, "gpt-5.5", []llms.CallOption{tools}, "/responses"},
		"gpt-5.4-mini delegating its depth": {openAI, "gpt-5.4-mini", []llms.CallOption{
			tools, llms.WithAdaptiveReasoning(""),
		}, "/chat/completions"},
		"gpt-5.6-terra at effort none with a budget": {openAI, "gpt-5.6-terra", []llms.CallOption{
			tools, llms.WithReasoning(llms.ReasoningEffort(reasoning.OpenAIDisableEffort), 3000),
		}, "/responses"},
		"gpt-5.6-terra with a tool that has no function": {openAI, "gpt-5.6-terra", []llms.CallOption{
			llms.WithTools([]llms.Tool{{Type: "function"}}),
		}, "/chat/completions"},
		"gpt-5.6-terra thinking off in the extra body": {openAI, "gpt-5.6-terra", []llms.CallOption{
			tools, llms.WithExtraBody(map[string]any{"reasoning_effort": "none"}),
		}, "/chat/completions"},
	} {
		path, body := routedCall(t, tc.baseURL, tc.model, tc.opts...)
		require.True(t, strings.HasSuffix(path, tc.path), "%s: %s", name, path)
		require.Equal(t, tc.model, body["model"], name)
		if tc.path == "/responses" {
			require.Equal(t, false, body["store"], name)
		}
	}

	path, body := routedCall(t, openAI, "gpt-4.1", tools, llms.WithModel("gpt-6-astra"))
	require.Equal(t, "/responses", path)
	require.Equal(t, "gpt-6-astra", body["model"])
}

func TestAToolTurnGoesBackAsResponsesItems(t *testing.T) {
	t.Parallel()

	const model = "gpt-6-luna"
	thought := reasoning.FromBlocks([]reasoning.Block{
		{ID: "rs_1", Text: "Scan first.", Redacted: []byte("enc-1")},
		{ID: "rs_2", Redacted: []byte("enc-2"), AfterToolCalls: 1},
	}).WrittenBy(model)
	claude := reasoning.FromBlocks([]reasoning.Block{{Text: "earlier", Signature: []byte("sig")}}).WrittenBy("claude-opus-5-5")
	history := []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeSystem, "rules"),
		llms.TextParts(llms.ChatMessageTypeHuman, "Hello."),
		{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{llms.TextPartWithReasoning("Hi.", claude)}},
		{Role: llms.ChatMessageTypeHuman, Parts: []llms.ContentPart{
			llms.TextPart("Scan host A."), llms.ImageURLContent{URL: "https://example.com/net.png", Detail: "low"},
		}},
		{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{
			llms.TextPartWithReasoning("Starting a scan.", thought),
			llms.ToolCall{ID: "call_1", Type: "function", FunctionCall: &llms.FunctionCall{Name: "lookup", Arguments: `{"host":"A"}`}},
		}},
		{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{
			llms.ToolCallResponse{ToolCallID: "call_1", Name: "lookup", Content: "22/tcp open"},
		}},
	}

	doer := &bodyDoer{}
	llm := newUnitLLM(t, WithModel(model), WithHTTPClient(doer))
	_, err := llm.GenerateContent(context.Background(), history, llms.WithTools([]llms.Tool{astraTool()}),
		llms.WithToolChoice(llms.ToolChoice{Type: "function", Function: &llms.FunctionReference{Name: "lookup"}}),
		llms.WithReasoning(llms.ReasoningHigh, 0), llms.WithMaxTokens(2048))
	require.NoError(t, err)
	require.Equal(t, "/v1/responses", doer.path)

	var body map[string]any
	require.NoError(t, json.Unmarshal(doer.body, &body))
	require.Equal(t, []any{
		map[string]any{"type": "message", "role": "system", "content": "rules"},
		map[string]any{"type": "message", "role": "user", "content": "Hello."},
		map[string]any{"type": "message", "role": "assistant", "content": "Hi.", "phase": "final_answer"},
		map[string]any{"type": "message", "role": "user", "content": []any{
			map[string]any{"type": "input_text", "text": "Scan host A."},
			map[string]any{"type": "input_image", "image_url": "https://example.com/net.png", "detail": "low"},
		}},
		map[string]any{"type": "reasoning", "id": "rs_1", "encrypted_content": "enc-1",
			"summary": []any{map[string]any{"type": "summary_text", "text": "Scan first."}}},
		map[string]any{"type": "message", "role": "assistant", "content": "Starting a scan.", "phase": "commentary"},
		map[string]any{"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": `{"host":"A"}`},
		map[string]any{"type": "reasoning", "id": "rs_2", "encrypted_content": "enc-2", "summary": []any{}},
		map[string]any{"type": "function_call_output", "call_id": "call_1", "output": "22/tcp open"},
	}, body["input"])
	require.Equal(t, map[string]any{"effort": "high"}, body["reasoning"])
	require.Equal(t, map[string]any{"type": "function", "name": "lookup"}, body["tool_choice"])
	require.InDelta(t, 2048, body["max_output_tokens"], 0)
	require.NotContains(t, body, "messages")
	require.NotContains(t, body, "max_completion_tokens")
}

const responsesToolAnswer = `{"id":"resp_1","object":"response","model":"gpt-6-luna","status":"completed","output":[` +
	`{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"Scan first."}],"encrypted_content":"enc-1"},` +
	`{"type":"message","id":"msg_1","status":"completed","role":"assistant","phase":"commentary",` +
	`"content":[{"type":"output_text","text":"Starting a scan.","annotations":[]}]},` +
	`{"type":"function_call","id":"fc_1","call_id":"call_1","name":"lookup","arguments":"{\"host\":\"A\"}","status":"completed"},` +
	`{"type":"reasoning","id":"rs_2","summary":[],"encrypted_content":"enc-2"}],` +
	`"usage":{"input_tokens":81,"input_tokens_details":{"cached_tokens":64,"cache_write_tokens":8},` +
	`"output_tokens":1035,"output_tokens_details":{"reasoning_tokens":832},"total_tokens":1116}}`

func TestAResponsesAnswerComesBackAsTheChoiceAndGoesBackAsItCame(t *testing.T) {
	t.Parallel()

	const model = "gpt-6-luna"
	doer := &responsesDoer{answer: responsesToolAnswer}
	llm := newUnitLLM(t, WithModel(model), WithHTTPClient(doer))
	question := llms.TextParts(llms.ChatMessageTypeHuman, "Scan host A.")
	resp, err := llm.GenerateContent(context.Background(), []llms.MessageContent{question},
		llms.WithTools([]llms.Tool{astraTool()}))
	require.NoError(t, err)

	choice := resp.Choices[0]
	require.Equal(t, "Starting a scan.", choice.Content)
	require.Equal(t, "tool_calls", choice.StopReason)
	require.Equal(t, []llms.ToolCall{{ID: "call_1", Type: "function",
		FunctionCall: &llms.FunctionCall{Name: "lookup", Arguments: `{"host":"A"}`}}}, choice.ToolCalls)
	require.Equal(t, model, choice.Reasoning.Model)
	require.Equal(t, []reasoning.Block{
		{ID: "rs_1", Text: "Scan first.", Redacted: []byte("enc-1")},
		{ID: "rs_2", Redacted: []byte("enc-2"), AfterToolCalls: 1, AfterTexts: 1},
	}, choice.Reasoning.Sequence())
	for key, want := range map[string]int{
		"PromptTokens": 81, "CompletionTokens": 1035, "TotalTokens": 1116, "ReasoningTokens": 832,
		"CacheReadInputTokens": 64, "CacheCreationInputTokens": 8,
	} {
		require.Equal(t, want, choice.GenerationInfo[key], key)
	}

	next := []llms.MessageContent{question, choice.Message(), {Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{
		llms.ToolCallResponse{ToolCallID: "call_1", Name: "lookup", Content: "22/tcp open"},
	}}}
	_, err = llm.GenerateContent(context.Background(), next, llms.WithTools([]llms.Tool{astraTool()}))
	require.NoError(t, err)
	var body map[string]any
	require.NoError(t, json.Unmarshal(doer.body, &body))
	input := body["input"].([]any)
	types := make([]string, 0, len(input))
	for _, item := range input {
		types = append(types, item.(map[string]any)["type"].(string))
	}
	require.Equal(t, []string{"message", "reasoning", "message", "function_call", "reasoning", "function_call_output"}, types,
		"the output items in the order they came, then the tool result")
}

func wireReasoning(id string) map[string]any {
	return map[string]any{"type": "reasoning", "id": id, "summary": []any{}, "encrypted_content": "enc-" + id}
}

func wireMessage(phase, text string) map[string]any {
	return map[string]any{"type": "message", "role": "assistant", "content": text, "phase": phase}
}

func wireCall(id string) map[string]any {
	return map[string]any{"type": "function_call", "call_id": id, "name": "lookup", "arguments": `{}`}
}

func TestEachAssistantItemGoesBackInItsPlaceWithItsPhase(t *testing.T) {
	t.Parallel()

	for name, items := range map[string][]map[string]any{
		"a preamble and the answer": {
			wireReasoning("rs_1"), wireMessage("commentary", "I'll inspect the logs."),
			wireReasoning("rs_2"), wireMessage("final_answer", "Root cause: race."),
		},
		"reasoning after the preamble": {
			wireReasoning("rs_1"), wireMessage("commentary", "Checking."), wireReasoning("rs_2"), wireCall("call_1"),
		},
		"a preamble alone": {wireMessage("commentary", "Working on it.")},
		"a preamble before each call": {
			wireReasoning("rs_1"), wireMessage("commentary", "Scanning A."), wireCall("call_1"),
			wireReasoning("rs_2"), wireMessage("commentary", "Scanning B."), wireCall("call_2"),
		},
	} {
		require.Equal(t, items, replayedAssistantItems(t, items, (*llms.ContentChoice).Message), name)
	}
}

func TestAThoughtGoesBackInItsPlaceFromATurnStoredByItsFields(t *testing.T) {
	t.Parallel()

	items := []map[string]any{
		wireReasoning("rs_1"), wireMessage("commentary", "Checking."), wireReasoning("rs_2"), wireCall("call_1"),
		wireReasoning("rs_3"), wireCall("call_2"),
	}
	byItsFields := func(choice *llms.ContentChoice) llms.MessageContent {
		turn := llms.MessageContent{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{
			llms.TextPartWithReasoning(choice.Content, choice.Reasoning),
		}}
		for _, call := range choice.ToolCalls {
			turn.Parts = append(turn.Parts, call)
		}
		return turn
	}
	require.Equal(t, items, replayedAssistantItems(t, items, byItsFields))
	require.Equal(t, items, replayedAssistantItems(t, items, byItsFields, llms.WithStreamingFunc(new(heardStream).hear)))

	answer := []map[string]any{wireReasoning("rs_1"), wireMessage("final_answer", "Done.")}
	afterAnEmptyText := append([]map[string]any{wireMessage("commentary", "")}, answer...)
	require.Equal(t, answer, replayedAssistantItems(t, afterAnEmptyText, byItsFields))
}

func replayedAssistantItems(
	t *testing.T, items []map[string]any, stored func(*llms.ContentChoice) llms.MessageContent, stream ...llms.CallOption,
) []map[string]any {
	t.Helper()

	output := make([]any, 0, len(items))
	for _, item := range items {
		if item["type"] == "message" {
			item = map[string]any{"type": "message", "id": "msg", "status": "completed", "role": "assistant", "phase": item["phase"],
				"content": []any{map[string]any{"type": "output_text", "text": item["content"], "annotations": []any{}}}}
		}
		output = append(output, item)
	}
	answer, err := json.Marshal(map[string]any{"id": "resp_1", "model": "gpt-6-luna", "status": "completed", "output": output})
	require.NoError(t, err)
	if len(stream) > 0 {
		events := ""
		for _, item := range output {
			event, err := json.Marshal(map[string]any{"type": "response.output_item.done", "item": item})
			require.NoError(t, err)
			events += "data: " + string(event) + "\n\n"
		}
		answer = []byte(events + `data: {"type":"response.completed","response":{"status":"completed","output":[]}}` + "\n\n")
	}

	doer := &responsesDoer{answer: string(answer)}
	llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(doer))
	question := llms.TextParts(llms.ChatMessageTypeHuman, "Why did it fail?")
	opts := append(stream, llms.WithTools([]llms.Tool{astraTool()}))
	resp, err := llm.GenerateContent(context.Background(), []llms.MessageContent{question}, opts...)
	require.NoError(t, err)

	turn, err := json.Marshal(stored(resp.Choices[0]))
	require.NoError(t, err)
	var replayed llms.MessageContent
	require.NoError(t, json.Unmarshal(turn, &replayed))
	calls := resp.Choices[0].ToolCalls
	next := make([]llms.MessageContent, 0, 2+len(calls))
	next = append(next, question, replayed)
	for _, call := range calls {
		next = append(next, llms.MessageContent{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{
			llms.ToolCallResponse{ToolCallID: call.ID, Name: "lookup", Content: "done"},
		}})
	}
	_, err = llm.GenerateContent(context.Background(), next, opts...)
	require.NoError(t, err)

	var body struct {
		Input []map[string]any `json:"input"`
	}
	require.NoError(t, json.Unmarshal(doer.body, &body))
	require.Equal(t, map[string]any{"type": "message", "role": "user", "content": "Why did it fail?"}, body.Input[0])
	results := body.Input[len(body.Input)-len(calls):]
	for i, call := range calls {
		require.Equal(t, map[string]any{"type": "function_call_output", "call_id": call.ID, "output": "done"}, results[i])
	}
	return body.Input[1 : len(body.Input)-len(calls)]
}

func TestATruncatedResponsesAnswerIsReportedAsTruncated(t *testing.T) {
	t.Parallel()

	doer := &responsesDoer{answer: `{"id":"resp_1","model":"gpt-6-luna","status":"incomplete",` +
		`"incomplete_details":{"reason":"max_output_tokens"},"output":[]}`}
	llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(doer))
	resp, err := llm.GenerateContent(context.Background(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
		llms.WithTools([]llms.Tool{astraTool()}))
	require.NoError(t, err)
	require.True(t, resp.Choices[0].Truncated)
}

func TestAResponsesCallWithoutAnIDGetsOneForItsResult(t *testing.T) {
	t.Parallel()

	doer := &responsesDoer{answer: `{"id":"resp_1","status":"completed","output":[{"type":"function_call","name":"lookup","arguments":"{}"}]}`}
	llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(doer))
	resp, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
		llms.WithTools([]llms.Tool{astraTool()}))
	require.NoError(t, err)

	require.Len(t, resp.Choices[0].ToolCalls, 1)
	require.Regexp(t, madeCallID, resp.Choices[0].ToolCalls[0].ID)
	require.Equal(t, []llms.ContentPart{resp.Choices[0].ToolCalls[0]}, resp.Choices[0].Message().Parts)
}

func TestTheResponsesRequestReportsWhatItHasNoFieldFor(t *testing.T) {
	t.Parallel()

	tools := llms.WithTools([]llms.Tool{astraTool()})
	doer := &bodyDoer{}
	llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(doer))
	resp, err := llm.GenerateContent(context.Background(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
		tools, llms.WithSeed(7), llms.WithN(2))
	require.NoError(t, err)
	dropped := map[string]string{}
	for _, w := range resp.Warnings {
		if w.Kind == llms.WarningDrop {
			dropped[w.Option] = w.Asked
			require.Equal(t, "gpt-6-luna", w.Model)
		}
	}
	require.Equal(t, "7", dropped["WithSeed"])
	require.Equal(t, "2", dropped["WithN"])
	var body map[string]any
	require.NoError(t, json.Unmarshal(doer.body, &body))
	require.NotContains(t, body, "seed")
	require.NotContains(t, body, "n")

	doer = &bodyDoer{}
	llm = newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(doer))
	resp, err = llm.GenerateContent(context.Background(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
		tools, llms.WithN(1))
	require.NoError(t, err)
	require.Empty(t, resp.Warnings, "one choice is all the Responses API returns")
	var single map[string]any
	require.NoError(t, json.Unmarshal(doer.body, &single))
	require.NotContains(t, single, "n")

	for _, tc := range []struct {
		model string
		opts  []llms.CallOption
	}{
		{"gpt-6-astra", nil},
		{"gpt-5.6-terra", nil},
		{"gpt-5.6-terra", []llms.CallOption{llms.WithReasoningDisabled()}},
		{"gpt-5.4-mini", []llms.CallOption{llms.WithReasoningDisabled()}},
	} {
		doer = &bodyDoer{}
		llm = newUnitLLM(t, WithModel(tc.model), WithHTTPClient(doer))
		_, err = llm.GenerateContent(context.Background(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
			append(tc.opts, tools, llms.WithStopWords([]string{"END"}))...)
		var stop *reasoning.ErrStopWordsUnsupported
		require.ErrorAs(t, err, &stop, tc.model)
		require.Nil(t, doer.body, "%s: refused before the network", tc.model)
	}
}

func TestALiteLLMPassThroughToOpenAIIsOpenAIsOwnAPI(t *testing.T) {
	t.Parallel()

	tools := llms.WithTools([]llms.Tool{astraTool()})
	for baseURL, path := range map[string]string{ //nolint:gosec
		"https://litellm.example.com/openai/v1":              "/openai/v1/chat/completions",
		"https://litellm.example.com/openai_passthrough/v1":  "/openai_passthrough/v1/responses",
		"https://litellm.example.com/openai_passthrough/v1/": "/openai_passthrough/v1/responses",
		"https://gw.internal/litellm/openai_passthrough/v1":  "/litellm/openai_passthrough/v1/responses",
		"https://gw.internal/litellm/openai/v1":              "/litellm/openai/v1/chat/completions",
		"https://apim.azure-api.net/openai/v1":               "/openai/v1/chat/completions",
		"https://litellm.example.com/v1":                     "/v1/chat/completions",
		"https://litellm.example.com/openai/deployments/x":   "/openai/deployments/x/chat/completions",
		"https://openrouter.ai/api/v1":                       "/api/v1/chat/completions",
		"https://pentagi.openai.azure.com/openai/v1":         "/openai/v1/chat/completions",
	} {
		doer := &bodyDoer{}
		llm := newUnitLLM(t, WithBaseURL(baseURL), WithModel("gpt-5.6-terra"), WithHTTPClient(doer))
		_, err := llm.GenerateContent(context.Background(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, tools)
		require.NoError(t, err, baseURL)
		require.Equal(t, path, doer.path, baseURL)
	}
}

func TestResponsesCarriesStructuredOutputAndVerbosityInText(t *testing.T) {
	t.Parallel()

	schema := `{"type":"object","properties":{"host":{"type":"string"}},"required":["host"],"additionalProperties":false}`
	doer := &bodyDoer{content: `{"host":"A"}`}
	llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(doer))
	resp, err := llm.GenerateContent(context.Background(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "scan")},
		llms.WithTools([]llms.Tool{astraTool()}), llms.WithVerbosity("low"),
		llms.WithStructuredOutput(llms.StructuredOutputConfig{Name: "scan", Schema: json.RawMessage(schema)}))
	require.NoError(t, err)
	require.Equal(t, `{"host":"A"}`, resp.Choices[0].Content)
	require.Equal(t, "/v1/responses", doer.path)

	var body map[string]any
	require.NoError(t, json.Unmarshal(doer.body, &body))
	var wantSchema any
	require.NoError(t, json.Unmarshal([]byte(schema), &wantSchema))
	require.Equal(t, map[string]any{
		"format":    map[string]any{"type": "json_schema", "name": "scan", "schema": wantSchema, "strict": true},
		"verbosity": "low",
	}, body["text"])
	require.NotContains(t, body, "response_format")
}

func TestResponsesCommentaryIsSeparateFromTheStructuredAnswer(t *testing.T) {
	t.Parallel()

	const answer = `{"status":"completed","output":[` +
		`{"type":"message","phase":"commentary","content":[{"type":"output_text","text":"Checking."}]},` +
		`{"type":"message","phase":"final_answer","content":[{"type":"output_text","text":"{\"answer\":\"ok\"}"}]}]}`
	for _, tc := range []struct {
		name string
		opts []llms.CallOption
		want string
	}{
		{"without schema", nil, `Checking.{"answer":"ok"}`},
		{"with schema", []llms.CallOption{llms.WithStructuredOutput(llms.StructuredOutputConfig{
			Name: "result", Schema: objectSchema(),
		})}, `{"answer":"ok"}`},
		{"in JSON mode", []llms.CallOption{llms.WithJSONMode()}, `{"answer":"ok"}`},
		{"in an extra body's JSON mode", []llms.CallOption{llms.WithExtraBody(map[string]any{
			"response_format": map[string]any{"type": "json_object"},
		})}, `{"answer":"ok"}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			doer := &responsesDoer{answer: answer}
			llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(doer))
			resp, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
				append(tc.opts, lookupTool)...)
			require.Equal(t, "/v1/responses", doer.path)
			require.NoError(t, err)
			require.Equal(t, tc.want, resp.Choices[0].Content)
			require.Equal(t, []llms.ContentPart{
				llms.TextContent{Phase: "commentary", Text: "Checking."},
				llms.TextContent{Phase: "final_answer", Text: `{"answer":"ok"}`},
			}, resp.Choices[0].Parts)
		})
	}
}

type answering func(*http.Request) (*http.Response, error)

func (a answering) Do(req *http.Request) (*http.Response, error) { return a(req) }

func TestAResponsesCallCarriesTheKeyAndReportsALostConnection(t *testing.T) {
	t.Parallel()

	lost := errors.New("connection lost")
	var key string
	llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithToken("the key"), WithHTTPClient(answering(func(req *http.Request) (*http.Response, error) {
		key = req.Header.Get("Authorization")
		return nil, lost
	})))
	_, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, lookupTool)
	require.ErrorIs(t, err, lost)
	require.Equal(t, "Bearer the key", key)
}

func TestAResponsesStreamHoldsALineOfAnyLength(t *testing.T) {
	t.Parallel()

	long := strings.Repeat("sixty rooms ", 20_000)
	delta, err := json.Marshal(map[string]string{"type": "response.output_text.delta", "item_id": "msg_1", "delta": long})
	require.NoError(t, err)
	var heard heardStream
	llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(&responsesDoer{answer: "event: response.output_text.delta\ndata: " + string(delta) + "\n\n" +
		`data: {"type":"response.completed","response":{"id":"resp_1","model":"m","status":"completed","output":[]}}` + "\n\n"}))
	_, err = llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
		lookupTool, llms.WithStreamingFunc(heard.hear))
	require.NoError(t, err)
	require.Equal(t, long, heard.text)
}

func TestResponsesReportsAnErrorEnvelopeWithHTTP200(t *testing.T) {
	t.Parallel()

	doer := &responsesDoer{answer: `{"error":{"message":"overloaded"}}`}
	llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(doer))
	_, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, lookupTool)
	require.Equal(t, "/v1/responses", doer.path)
	require.ErrorIs(t, err, llms.ErrStreamFailed)
	require.ErrorContains(t, err, "overloaded")
}

func TestAResponsesAnswerThatSaysNothingIsNoAnswer(t *testing.T) {
	t.Parallel()

	streamed, asJSON := llms.WithStreamingFunc(new(heardStream).hear), llms.WithJSONMode()
	for _, tc := range []struct {
		answer string
		opts   []llms.CallOption
		want   error
	}{
		{answer: `{}`, want: ErrEmptyResponse},
		{answer: `{}`, opts: []llms.CallOption{asJSON}, want: ErrEmptyResponse},
		{answer: `{}`, opts: []llms.CallOption{streamed}, want: ErrEmptyResponse},
		{answer: `null`, want: ErrEmptyResponse},
		{answer: `null`, opts: []llms.CallOption{streamed}, want: llms.ErrIncompleteStream},
		{answer: `{"ok":true}`, want: ErrEmptyResponse},
	} {
		doer := &responsesDoer{answer: tc.answer}
		resp, err := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(doer)).GenerateContent(t.Context(),
			[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "look it up")}, append(tc.opts, lookupTool)...)

		require.Equal(t, "/v1/responses", doer.path)
		require.ErrorIs(t, err, tc.want, tc.answer)
		require.Nil(t, resp, tc.answer)
	}
}

func TestAFailedResponseStaysOneWhenTheServerLeavesItsBodyEmpty(t *testing.T) {
	t.Parallel()

	for said, before := range map[string]string{
		"": "", "half of": `data: {"type":"response.output_text.delta","item_id":"msg_1","delta":"half of"}` + "\n\n",
	} {
		doer := &responsesDoer{answer: before + `data: {"type":"response.failed","response":{}}` + "\n\n"}
		resp, err := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(doer)).GenerateContent(t.Context(),
			[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "look it up")},
			llms.WithStreamingFunc(new(heardStream).hear), lookupTool)

		require.ErrorIs(t, err, llms.ErrStreamFailed)
		require.Equal(t, said, resp.Choices[0].Content)
	}
}

func TestAStreamedResponsesAnswerReachesTheCallerAsItComes(t *testing.T) {
	t.Parallel()

	var final bytes.Buffer
	require.NoError(t, json.Compact(&final, []byte(responsesToolAnswer)))
	doer := &responsesDoer{answer: "event: response.output_text.delta\n" +
		`data: {"type":"response.output_text.delta","item_id":"msg_1","output_index":1,"content_index":0,"delta":"Starting "}` + "\n\n" +
		"event: response.output_text.delta\n" +
		`data: {"type":"response.output_text.delta","item_id":"msg_1","output_index":1,"content_index":0,"delta":"a scan."}` + "\n\n" +
		"event: response.output_item.done\n" +
		`data: {"type":"response.output_item.done","output_index":2,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"lookup","arguments":"{\"host\":\"A\"}"}}` + "\n\n" +
		"event: response.completed\n" +
		`data: {"type":"response.completed","response":` + final.String() + "}\n\n"}
	llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(doer))

	var text strings.Builder
	var calls []streaming.ToolCall
	resp, err := llm.GenerateContent(context.Background(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "scan")},
		llms.WithTools([]llms.Tool{astraTool()}),
		llms.WithStreamingFunc(func(_ context.Context, chunk streaming.Chunk) error {
			text.WriteString(chunk.Content)
			if chunk.Type == streaming.ChunkTypeToolCall {
				calls = append(calls, chunk.ToolCall)
			}
			return nil
		}))
	require.NoError(t, err)

	var body map[string]any
	require.NoError(t, json.Unmarshal(doer.body, &body))
	require.Equal(t, true, body["stream"])
	require.Equal(t, "Starting a scan.", text.String())
	require.Equal(t, []streaming.ToolCall{streaming.NewToolCall("call_1", "lookup", `{"host":"A"}`)}, calls)
	require.Equal(t, "Starting a scan.", resp.Choices[0].Content)
	require.Len(t, resp.Choices[0].Reasoning.Sequence(), 2)
	require.Equal(t, 1116, resp.Choices[0].GenerationInfo["TotalTokens"])
}

func TestAResponsesStreamThatEndsEarlyReturnsWhatArrivedWithTheError(t *testing.T) {
	t.Parallel()

	const (
		thought = "event: response.reasoning_summary_text.delta\n" +
			`data: {"type":"response.reasoning_summary_text.delta","item_id":"rs_1","output_index":0,"summary_index":0,"delta":"Scan "}` + "\n\n" +
			"event: response.reasoning_summary_text.delta\n" +
			`data: {"type":"response.reasoning_summary_text.delta","item_id":"rs_1","output_index":0,"summary_index":0,"delta":"first."}` + "\n\n"
		text = "event: response.output_text.delta\n" +
			`data: {"type":"response.output_text.delta","item_id":"msg_1","output_index":0,"content_index":0,"delta":"Checking "}` + "\n\n" +
			"event: response.output_text.delta\n" +
			`data: {"type":"response.output_text.delta","item_id":"msg_1","output_index":0,"content_index":0,"delta":"both hosts."}` + "\n\n"
		call = "event: response.output_item.done\n" +
			`data: {"type":"response.output_item.done","output_index":1,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"lookup","arguments":"{\"host\":\"A\"}"}}` + "\n\n"
		cutCall = "event: response.function_call_arguments.delta\n" +
			`data: {"type":"response.function_call_arguments.delta","item_id":"fc_2","output_index":2,"delta":"{\"host\":\"B"}` + "\n\n"
		failure       = "event: error\n" + `data: {"type":"error","code":"server_error","message":"overloaded"}` + "\n\n"
		failed        = `data: {"type":"response.failed","response":{"status":"failed","error":{"message":"overloaded"},"output":[]}}` + "\n\n"
		stub          = `data: {"type":"response.failed","response":{"status":"failed","error":{"message":"overloaded"},"output":[{"type":"reasoning","id":"rs_1","summary":[]}]}}` + "\n\n"
		emptyStubs    = `data: {"type":"response.failed","response":{"status":"failed","error":{"message":"overloaded"},"output":[{"type":"message"},{"type":"message"},{"type":"message"}]}}` + "\n\n"
		silentFailure = `data: {"type":"response.failed","response":{"status":"failed","error":null,"output":[]}}` + "\n\n"
		finished      = "event: response.output_text.delta\n" +
			`data: {"type":"response.output_text.delta","item_id":"msg_1","output_index":0,"content_index":0,"delta":"Checking both"}` + "\n\n" +
			"event: response.output_item.done\n" +
			`data: {"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"msg_1","role":"assistant","content":[{"type":"output_text","text":"Checking both hosts."}]}}` + "\n\n"
	)
	for name, tc := range map[string]struct {
		stream     string
		failOnCall bool
		want       error
	}{
		"a stream cut before its final event": {stream: text + call + cutCall, want: llms.ErrIncompleteStream},
		"an error event inside the stream":    {stream: text + call + cutCall + failure, want: llms.ErrStreamFailed},
		"a failed response with empty output": {stream: text + call + failed, want: llms.ErrStreamFailed},
		"a failed response with a stub":       {stream: text + call + stub, want: llms.ErrStreamFailed},
		"a failed response with empty stubs":  {stream: text + call + emptyStubs, want: llms.ErrStreamFailed},
		"a failed response without a reason":  {stream: text + call + silentFailure, want: llms.ErrStreamFailed},
		"a callback that fails":               {stream: text + call + cutCall + failure, failOnCall: true},
		"a message finished before the cut":   {stream: finished + call + cutCall, want: llms.ErrIncompleteStream},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(&responsesDoer{answer: thought + tc.stream}))
			stop := errors.New("the caller stopped reading")
			resp, err := llm.GenerateContent(context.Background(),
				[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "scan A and B")},
				llms.WithTools([]llms.Tool{astraTool()}),
				llms.WithStreamingFunc(func(_ context.Context, chunk streaming.Chunk) error {
					if tc.failOnCall && chunk.Type == streaming.ChunkTypeToolCall {
						return stop
					}
					return nil
				}))

			if tc.failOnCall {
				require.ErrorIs(t, err, stop)
			} else {
				require.ErrorIs(t, err, tc.want)
			}
			require.NotNil(t, resp)
			require.Len(t, resp.Choices, 1)
			require.Equal(t, "Checking both hosts.", resp.Choices[0].Content)
			require.Equal(t, "Scan first.", resp.Choices[0].Reasoning.Content)
			require.Len(t, resp.Choices[0].ToolCalls, 1, "a call whose arguments did not finish is left out")
			require.Equal(t, "call_1", resp.Choices[0].ToolCalls[0].ID)
			require.Empty(t, resp.Choices[0].StopReason, "an answer that did not finish claims no stop reason")
		})
	}
}

func TestACutResponsesStreamKeepsTheRefusal(t *testing.T) {
	t.Parallel()

	llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(&responsesDoer{answer: streamOfEvents(
		`{"type":"response.refusal.delta","item_id":"msg_1","delta":"I cannot "}`,
		`{"type":"response.refusal.delta","item_id":"msg_1","delta":"help."}`,
	)}))
	resp, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "scan A")},
		lookupTool, llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))

	require.ErrorIs(t, err, llms.ErrIncompleteStream)
	require.NotNil(t, resp)
	require.Equal(t, "I cannot help.", resp.Choices[0].GenerationInfo["Refusal"])
}

func TestACutResponsesStreamKeepsATextApartFromTheRefusalBehindIt(t *testing.T) {
	t.Parallel()

	llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(&responsesDoer{answer: streamOfEvents(
		`{"type":"response.output_text.delta","item_id":"msg_1","delta":"Checking both hosts"}`,
		`{"type":"response.refusal.delta","item_id":"msg_1","delta":"I cannot help."}`,
	)}))
	resp, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "scan A")},
		lookupTool, llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))

	require.ErrorIs(t, err, llms.ErrIncompleteStream)
	require.Equal(t, "Checking both hosts", resp.Choices[0].Content)
	require.Equal(t, "I cannot help.", resp.Choices[0].GenerationInfo["Refusal"])
}

func TestAnEmptyStubOfTheLastEventDoesNotReplaceWhatWasSaid(t *testing.T) {
	t.Parallel()

	const thought = `{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"two hosts"}]}`
	for name, tc := range map[string]struct{ event, stub string }{
		"failed, a message without parts":    {"failed", `{"type":"message","id":"msg_1","content":[]}`},
		"incomplete, a message without text": {"incomplete", `{"type":"message","id":"msg_1","content":[{"type":"output_text","text":""}]}`},
		"completed, a message without parts": {"completed", `{"type":"message","id":"msg_1","content":[]}`},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(&responsesDoer{answer: streamOfEvents(
				`{"type":"response.reasoning_summary_text.delta","item_id":"rs_1","delta":"two hosts"}`,
				`{"type":"response.output_item.done","item":`+thought+`}`,
				`{"type":"response.output_text.delta","item_id":"msg_1","delta":"Checking both hosts"}`,
				`{"type":"response.`+tc.event+`","response":{"id":"resp_1","status":"`+tc.event+`","output":[`+thought+`,`+tc.stub+`]}}`,
			)}))
			resp, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "scan A")},
				lookupTool, llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))

			require.Equal(t, tc.event == "failed", err != nil, "%v", err)
			require.Equal(t, "Checking both hosts", resp.Choices[0].Content)
			require.Equal(t, "two hosts", resp.Choices[0].Reasoning.Content)
		})
	}
}

func TestAStubBesideWhatTheLastEventSaysTakesItsStreamedText(t *testing.T) {
	t.Parallel()

	const (
		first = `{"type":"message","id":"msg_1","content":[{"type":"output_text","text":"I look. "}]}`
		stub  = `{"type":"message","id":"msg_2","content":[]}`
		call  = `{"type":"function_call","id":"fc_1","call_id":"call_1","name":"nmap","arguments":"{}"}`
	)
	for beside, want := range map[string]string{first: "I look. Port 22 is open", call: "Port 22 is open"} {
		llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(&responsesDoer{answer: streamOfEvents(
			`{"type":"response.output_item.done","item":`+beside+`}`,
			`{"type":"response.output_text.delta","item_id":"msg_2","delta":"Port 22 is open"}`,
			`{"type":"response.incomplete","response":{"id":"resp_1","status":"incomplete","output":[`+beside+`,`+stub+`]}}`,
		)}))
		resp, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "scan A")},
			lookupTool, llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))

		require.NoError(t, err)
		require.Equal(t, want, resp.Choices[0].Content)
	}
}

func TestAThoughtAndACallTheLastEventLeavesEmptyAreTakenFromTheStream(t *testing.T) {
	t.Parallel()

	llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(&responsesDoer{answer: streamOfEvents(
		`{"type":"response.output_item.done","item":{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"two hosts"}],"encrypted_content":"seal"}}`,
		`{"type":"response.output_item.done","item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"nmap","arguments":"{\"host\":\"a\"}"}}`,
		`{"type":"response.completed","response":{"id":"resp_1","status":"completed","output":[`+
			`{"type":"reasoning","id":"rs_1","summary":[]},{"type":"function_call","id":"fc_1","call_id":"call_1","name":"nmap","arguments":""}]}}`,
	)}))
	resp, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "scan A")},
		lookupTool, llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))

	require.NoError(t, err)
	thought := resp.Choices[0].Reasoning
	require.Equal(t, "two hosts", thought.Content)
	require.Equal(t, "seal", string(thought.Blocks[0].Redacted))
	require.Equal(t, `{"host":"a"}`, resp.Choices[0].ToolCalls[0].FunctionCall.Arguments)
}

func TestStubsAloneInTheLastEventKeepWhatOnlyTheyHold(t *testing.T) {
	t.Parallel()

	llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(&responsesDoer{answer: streamOfEvents(
		`{"type":"response.reasoning_summary_text.delta","item_id":"rs_1","delta":"two hosts"}`,
		`{"type":"response.output_text.delta","item_id":"msg_1","delta":"Port 22 is open"}`,
		`{"type":"response.completed","response":{"id":"resp_1","status":"completed","output":[`+
			`{"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"seal"},{"type":"message","id":"msg_1","content":[]}]}}`,
	)}))
	resp, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "scan A")},
		llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }), lookupTool)

	require.NoError(t, err)
	require.Equal(t, "Port 22 is open", resp.Choices[0].Content)
	thought := resp.Choices[0].Reasoning
	require.Equal(t, "two hosts", thought.Content)
	require.Equal(t, "seal", string(thought.Blocks[0].Redacted))
}

func TestAStubWithoutAnIDTakesNoTextOfAnotherMessage(t *testing.T) {
	t.Parallel()

	const first = `{"type":"message","content":[{"type":"output_text","text":"I look. "}]}`
	llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(&responsesDoer{answer: streamOfEvents(
		`{"type":"response.output_item.done","item":`+first+`}`,
		`{"type":"response.incomplete","response":{"id":"resp_1","status":"incomplete","output":[`+first+`,{"type":"message","content":[]}]}}`,
	)}))
	resp, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "scan A")},
		lookupTool, llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))

	require.NoError(t, err)
	require.Equal(t, "I look. ", resp.Choices[0].Content)
}

func TestAnOutputItemThatIsNoObjectCostsOnlyItself(t *testing.T) {
	t.Parallel()

	ask := func(output, rest string) (*llms.ContentResponse, error) {
		llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(&responsesDoer{answer: `{"id":"resp_1","output":[` + output + `],` + rest + `}`}))
		return llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "scan A")}, lookupTool)
	}

	_, err := ask(`"x"`, `"status":"failed","error":{"message":"boom"}`)
	require.ErrorContains(t, err, "boom")

	resp, err := ask(`"x",{"type":"message","content":[{"type":"output_text","text":"Port 22 is open"}]}`,
		`"status":"completed","usage":{"input_tokens":12,"output_tokens":4,"total_tokens":16}`)
	require.NoError(t, err)
	require.Equal(t, "Port 22 is open", resp.Choices[0].Content)
	require.Equal(t, 16, resp.Choices[0].GenerationInfo["TotalTokens"])
}

func TestWhatOnlyTheLastEventHoldsIsKept(t *testing.T) {
	t.Parallel()

	const thinking = `{"type":"response.reasoning_summary_text.delta","item_id":"rs_1","delta":"two hosts"}`
	for name, tc := range map[string]struct {
		delta, item string
		check       func(*testing.T, *llms.ContentResponse, error)
	}{
		"a call": {
			`{"type":"response.output_text.delta","item_id":"msg_1","delta":"Checking"}`,
			`{"type":"function_call","id":"fc_1","call_id":"call_1","name":"nmap","arguments":"{}"}`,
			func(t *testing.T, resp *llms.ContentResponse, err error) {
				t.Helper()
				require.NoError(t, err)
				require.Len(t, resp.Choices[0].ToolCalls, 1)
				require.Equal(t, "nmap", resp.Choices[0].ToolCalls[0].FunctionCall.Name)
			},
		},
		"a refusal": {
			`{"type":"response.output_text.delta","item_id":"msg_1","delta":"Checking"}`,
			`{"type":"message","id":"msg_1","content":[{"type":"refusal","refusal":"I cannot help."}]}`,
			func(t *testing.T, _ *llms.ContentResponse, err error) {
				t.Helper()
				require.ErrorContains(t, err, "I cannot help.")
			},
		},
		"the seal of a thought": {
			thinking,
			`{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"two hosts"}],"encrypted_content":"c2VhbA=="}`,
			func(t *testing.T, resp *llms.ContentResponse, err error) {
				t.Helper()
				require.NoError(t, err)
				require.Len(t, resp.Choices[0].Reasoning.Blocks, 1)
				require.Equal(t, "c2VhbA==", string(resp.Choices[0].Reasoning.Blocks[0].Redacted))
			},
		},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(&responsesDoer{answer: streamOfEvents(tc.delta,
				`{"type":"response.completed","response":{"id":"resp_1","status":"completed","output":[`+tc.item+`]}}`)}))
			resp, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "scan A")},
				lookupTool, llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))

			tc.check(t, resp, err)
		})
	}
}

func TestAWholeResponsesAnswerIsReadAsFarAsItGoes(t *testing.T) {
	t.Parallel()

	const message = `"output":[{"type":"message","content":[{"type":"output_text","text":"sixty rooms"}]}]`
	ask := func(t *testing.T, answer string) (*llms.ContentResponse, error) {
		t.Helper()
		return newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(&responsesDoer{answer: answer})).GenerateContent(t.Context(),
			[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "how many?")}, lookupTool)
	}
	for name, answer := range map[string]string{
		"a count with a fraction":  `{"id":"r","status":"completed",` + message + `,"usage":{"input_tokens":7.5}}`,
		"an id that is a number":   `{"id":1,"status":"completed",` + message + `}`,
		"a content that is a text": `{"id":"r","status":"completed","output":[{"type":"message","content":"sixty rooms"}]}`,
	} {
		resp, err := ask(t, answer)
		require.NoError(t, err, name)
		require.Equal(t, "sixty rooms", resp.Choices[0].Content, name)
	}
	for answer, want := range map[string]string{
		`{"object":"error","message":"list index out of range","code":400}`: "list index out of range",
		`{"id":"r","status":"queued","output":[]}`:                          "came back queued",
		`{"id":"r","status":"cancelled","output":[]}`:                       "came back cancelled",
		`{"output":"sixty rooms"}`:                                          "cannot unmarshal string",
	} {
		_, err := ask(t, answer)
		require.ErrorContains(t, err, want, answer)
	}
}

func streamOfEvents(events ...string) string {
	return "data: " + strings.Join(events, "\n\ndata: ") + "\n\n"
}

func TestAResponsesCallKeepsItsArgumentsAndOneID(t *testing.T) {
	t.Parallel()

	const (
		call  = `{"type":"function_call","id":"fc_1","call_id":"call_1","name":"nmap","arguments":%s}`
		plain = `"{\"host\":\"A\"}"`
	)
	for name, item := range map[string]string{
		"arguments as an object": fmt.Sprintf(call, `{"host":"A"}`),
		"a call without its id":  strings.Replace(fmt.Sprintf(call, plain), `"call_id":"call_1",`, "", 1),
		"a call without any id":  strings.Replace(fmt.Sprintf(call, plain), `"id":"fc_1","call_id":"call_1",`, "", 1),
	} {
		final := `{"id":"resp_1","status":"completed","output":[` + item + `]}`
		for form, answer := range map[string]string{
			"whole": final,
			"streamed": streamOfEvents(`{"type":"response.output_item.done","item":`+item+`}`,
				`{"type":"response.completed","response":`+final+`}`),
		} {
			t.Run(name+", "+form, func(t *testing.T) {
				t.Parallel()

				var heard []streaming.ToolCall
				llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(&responsesDoer{answer: answer}))
				resp, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "scan A")},
					lookupTool, llms.WithStreamingFunc(func(_ context.Context, chunk streaming.Chunk) error {
						if chunk.Type == streaming.ChunkTypeToolCall {
							heard = append(heard, chunk.ToolCall)
						}
						return nil
					}))

				require.NoError(t, err)
				require.Len(t, resp.Choices[0].ToolCalls, 1)
				got := resp.Choices[0].ToolCalls[0]
				require.JSONEq(t, `{"host":"A"}`, got.FunctionCall.Arguments)
				require.Equal(t, []streaming.ToolCall{streaming.NewToolCall(got.ID, "nmap", got.FunctionCall.Arguments)}, heard)
			})
		}
	}
}

func TestABackgroundAnswerIsAskedForOnlyInAStream(t *testing.T) {
	t.Parallel()

	ask := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}
	background := llms.WithExtraBody(map[string]any{"background": true, "background_options": map[string]any{"completion_window": "8h"}})
	doer := &bodyDoer{}
	llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(doer))
	resp, err := llm.GenerateContent(t.Context(), ask, lookupTool, background)
	require.NoError(t, err)
	require.NotContains(t, string(doer.body), "background")
	require.Len(t, resp.Warnings, 2)
	require.Equal(t, "background", resp.Warnings[0].Asked)
	require.Equal(t, "background_options", resp.Warnings[1].Asked)

	for _, extra := range []map[string]any{{"background": false, "background_options": map[string]any{}}, {"background_options": map[string]any{}}} {
		resp, err = llm.GenerateContent(t.Context(), ask, lookupTool, llms.WithExtraBody(extra))
		require.NoError(t, err)
		require.Empty(t, resp.Warnings)
		require.Contains(t, string(doer.body), "background_options")
	}

	_, err = llm.GenerateContent(t.Context(), ask, lookupTool, background,
		llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))
	require.NoError(t, err)
	require.Contains(t, string(doer.body), `"background":true`)
	require.Contains(t, string(doer.body), `"completion_window":"8h"`)
}

func TestATextBesideToolResultsComesAfterAllOfThem(t *testing.T) {
	t.Parallel()

	call := func(id string) llms.ToolCall {
		return llms.ToolCall{ID: id, Type: "function", FunctionCall: &llms.FunctionCall{Name: "nmap", Arguments: `{}`}}
	}
	result := func(id string) llms.ToolCallResponse {
		return llms.ToolCallResponse{ToolCallID: id, Name: "nmap", Content: "22/tcp open"}
	}
	history := []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "scan"),
		{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{call("c1"), call("c2")}},
		{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{llms.TextPart("The reading is provisional"), result("c1")}},
		{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{result("c2")}},
	}
	for model, want := range map[string][]string{
		"gpt-4.1":    {"user", "assistant", "tool c1", "tool c2", "user The reading is provisional"},
		"gpt-6-luna": {"user", "function_call c1", "function_call c2", "function_call_output c1", "function_call_output c2", "user The reading is provisional"},
	} {
		doer := &bodyDoer{}
		_, err := newUnitLLM(t, WithModel(model), WithHTTPClient(doer)).GenerateContent(t.Context(), history, lookupTool)
		require.NoError(t, err)

		type item struct {
			Role, Type, Content string
			ToolCallID          string `json:"tool_call_id"`
			CallID              string `json:"call_id"`
		}
		var sent struct{ Messages, Input []item }
		require.NoError(t, json.Unmarshal(doer.body, &sent))
		items := append(sent.Messages, sent.Input...)
		got := make([]string, 0, len(items))
		for i, part := range items {
			text := part.Content
			if i == 0 || part.Role == "tool" {
				text = ""
			}
			got = append(got, strings.TrimSpace(cmp.Or(part.Role, part.Type)+" "+part.ToolCallID+part.CallID+text))
		}
		require.Equal(t, want, got, model)
	}
}

func TestAResponsesStreamCutBeforeAnythingArrivedReturnsNoAnswer(t *testing.T) {
	t.Parallel()

	created := "event: response.created\n" +
		`data: {"type":"response.created","response":{"id":"resp_1","status":"in_progress","output":[]}}` + "\n\n"
	llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(&responsesDoer{answer: created}))
	resp, err := llm.GenerateContent(context.Background(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "scan A and B")},
		llms.WithTools([]llms.Tool{astraTool()}),
		llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))

	require.ErrorIs(t, err, llms.ErrIncompleteStream)
	require.Nil(t, resp)
}

func TestTheResponsesRequestKeepsOnlyTheExtraBodyFieldsItHas(t *testing.T) {
	t.Parallel()

	doer := &bodyDoer{}
	llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(doer))
	resp, err := llm.GenerateContent(context.Background(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
		llms.WithTools([]llms.Tool{astraTool()}), llms.WithExtraBody(map[string]any{
			"max_completion_tokens": 100, "service_tier": "flex", "reasoning_effort": "high",
			"background_options": map[string]any{"completion_window": "24h"}, "storage_routing": map[string]any{"routing_key": "k"},
		}))
	require.NoError(t, err)
	require.Equal(t, "/v1/responses", doer.path)

	var body map[string]any
	require.NoError(t, json.Unmarshal(doer.body, &body))
	require.Equal(t, "flex", body["service_tier"])
	require.Equal(t, map[string]any{"completion_window": "24h"}, body["background_options"])
	require.Equal(t, map[string]any{"routing_key": "k"}, body["storage_routing"])
	require.Equal(t, map[string]any{"effort": "high"}, body["reasoning"])
	require.NotContains(t, body, "max_completion_tokens")
	require.NotContains(t, body, "reasoning_effort")
	require.Equal(t, []llms.Warning{{
		Kind: llms.WarningDrop, Option: "WithExtraBody", Model: "gpt-6-luna", Asked: "max_completion_tokens",
		Reason: "the Responses API has no such field",
	}}, resp.Warnings)
}

func TestTheFunctionCallBehaviorReachesResponsesAsTheToolChoice(t *testing.T) {
	t.Parallel()

	functions := llms.WithFunctions([]llms.FunctionDefinition{{Name: "lookup", Parameters: map[string]any{"type": "object"}}})
	for _, tc := range []struct {
		opts []llms.CallOption
		want any
	}{
		{opts: []llms.CallOption{functions, llms.WithFunctionCallBehavior(llms.FunctionCallBehaviorNone)}, want: "none"},
		{opts: []llms.CallOption{functions, llms.WithFunctionCallBehavior(llms.FunctionCallBehaviorAuto)}, want: "auto"},
		{opts: []llms.CallOption{functions, llms.WithFunctionCallBehavior(llms.FunctionCallBehaviorNone), llms.WithToolChoice("required")}, want: "required"},
		{opts: []llms.CallOption{functions, llms.WithFunctionCallBehavior(`{"name": "lookup"}`)}, want: map[string]any{"type": "function", "name": "lookup"}},
		{opts: []llms.CallOption{lookupTool, llms.WithFunctionCallBehavior(llms.FunctionCallBehaviorNone)}, want: "none"},
		{opts: []llms.CallOption{functions}},
	} {
		path, body := routedCall(t, "https://api.openai.com/v1", "gpt-6-luna", tc.opts...)

		require.Equal(t, "/responses", path)
		require.Equal(t, tc.want, body["tool_choice"])
	}
}

func TestTheResponsesRequestCarriesTheToolsAndTheChoiceAsAsked(t *testing.T) {
	t.Parallel()

	tool := llms.Tool{Type: "function", Function: &llms.FunctionDefinition{
		Name: "lookup", Description: "Looks a host up.", Parameters: map[string]any{"type": "object"},
	}}
	for choice, sent := range map[string]string{"required": "required", "any": "required", "auto": "auto", "none": "none"} {
		doer := &bodyDoer{}
		llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(doer))
		_, err := llm.GenerateContent(context.Background(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
			llms.WithTools([]llms.Tool{tool}), llms.WithToolChoice(choice), llms.WithMetadata(map[string]any{"flow": "7"}))
		require.NoError(t, err, choice)

		var body map[string]any
		require.NoError(t, json.Unmarshal(doer.body, &body))
		require.Equal(t, "/v1/responses", doer.path, choice)
		require.Equal(t, sent, body["tool_choice"], choice)
		require.Equal(t, []any{map[string]any{
			"type": "function", "name": "lookup", "description": "Looks a host up.",
			"parameters": map[string]any{"type": "object"}, "strict": false,
		}}, body["tools"], choice)
		require.Equal(t, map[string]any{"flow": "7"}, body["metadata"], choice)
	}
}

func TestAnImageGivenAsBytesGoesToResponsesAsADataURL(t *testing.T) {
	t.Parallel()

	doer := &bodyDoer{}
	llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(doer))
	_, err := llm.GenerateContent(context.Background(), []llms.MessageContent{{Role: llms.ChatMessageTypeHuman, Parts: []llms.ContentPart{
		llms.TextPart("What is on it?"), llms.BinaryPart("image/png", []byte("png")),
	}}}, llms.WithTools([]llms.Tool{astraTool()}))
	require.NoError(t, err)

	var body map[string]any
	require.NoError(t, json.Unmarshal(doer.body, &body))
	require.Equal(t, []any{map[string]any{"type": "message", "role": "user", "content": []any{
		map[string]any{"type": "input_text", "text": "What is on it?"},
		map[string]any{"type": "input_image", "image_url": "data:image/png;base64,cG5n"},
	}}}, body["input"])
}

func TestResponsesOmitsEmptyTextBesideAnImage(t *testing.T) {
	t.Parallel()

	doer := &bodyDoer{}
	llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(doer))
	_, err := llm.GenerateContent(t.Context(), []llms.MessageContent{{Role: llms.ChatMessageTypeHuman, Parts: []llms.ContentPart{
		llms.TextPart(""), llms.ImageURLContent{URL: "https://example.com/net.png"},
	}}}, lookupTool)
	require.NoError(t, err)
	require.Equal(t, "/v1/responses", doer.path)
	var body map[string]any
	require.NoError(t, json.Unmarshal(doer.body, &body))
	require.Equal(t, []any{map[string]any{"type": "message", "role": "user", "content": []any{
		map[string]any{"type": "input_image", "image_url": "https://example.com/net.png"},
	}}}, body["input"])
}

func TestAResponsesRefusalAndAFilteredAnswerReachTheCaller(t *testing.T) {
	t.Parallel()

	doer := &responsesDoer{answer: `{"id":"resp_1","model":"gpt-6-luna","status":"completed","output":[` +
		`{"type":"message","id":"msg_1","status":"completed","role":"assistant","content":[` +
		`{"type":"refusal","refusal":"I can't help with that."}]}]}`}
	llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(doer))
	_, err := llm.GenerateContent(context.Background(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
		llms.WithTools([]llms.Tool{astraTool()}))
	var refusal *llms.ErrModelRefusal
	require.ErrorAs(t, err, &refusal)
	require.Equal(t, "I can't help with that.", refusal.Message)

	doer = &responsesDoer{answer: `{"id":"resp_1","model":"gpt-6-luna","status":"incomplete",` +
		`"incomplete_details":{"reason":"content_filter"},"output":[]}`}
	llm = newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(doer))
	resp, err := llm.GenerateContent(context.Background(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
		llms.WithTools([]llms.Tool{astraTool()}))
	require.NoError(t, err)
	require.Equal(t, "content_filter", resp.Choices[0].StopReason)
}

func TestTheResponsesRequestCarriesTheSamplingTheChatRequestKept(t *testing.T) {
	t.Parallel()

	doer := &responsesDoer{answer: `{"id":"resp_1","model":"gpt-5.6-cyber","status":"completed","output":[` +
		`{"type":"message","id":"msg_1","status":"completed","role":"assistant","content":[{"type":"output_text","text":"ok"}]}]}`}
	llm := newUnitLLM(t, WithModel("gpt-5.6-cyber"), WithHTTPClient(doer))
	_, err := llm.GenerateContent(context.Background(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
		llms.WithReasoningDisabled(), llms.WithTemperature(0.3), llms.WithTopP(0.9))
	require.NoError(t, err)

	var body map[string]any
	require.NoError(t, json.Unmarshal(doer.body, &body))
	require.Equal(t, "/v1/responses", doer.path)
	require.InDelta(t, 0.3, body["temperature"], 1e-9)
	require.InDelta(t, 0.9, body["top_p"], 1e-9)
}

func TestTheResponsesRequestCarriesThePromptCacheKeyAndOptions(t *testing.T) {
	t.Parallel()

	path, body := routedCall(t, "https://api.openai.com/v1", "gpt-6-luna", llms.WithTools([]llms.Tool{astraTool()}),
		llms.WithPromptCacheKey("flow-7"), llms.WithCacheLayout(llms.CacheLayoutNone))
	require.Equal(t, "/responses", path)
	require.Equal(t, "flow-7", body["prompt_cache_key"])
	require.Equal(t, map[string]any{"mode": "explicit"}, body["prompt_cache_options"])

	_, body = routedCall(t, "https://api.openai.com/v1", "gpt-6-luna", llms.WithTools([]llms.Tool{astraTool()}))
	require.NotContains(t, body, "prompt_cache_key")
	require.NotContains(t, body, "prompt_cache_options")
}

func TestAResponsesAnswerReplayedOnChatCompletionsSendsPlainTextParts(t *testing.T) {
	t.Parallel()

	answer, err := json.Marshal(map[string]any{"id": "resp_1", "model": "gpt-6-luna", "status": "completed", "output": []any{
		wireReasoning("rs_1"),
		map[string]any{"type": "message", "id": "msg_1", "status": "completed", "role": "assistant", "phase": "commentary",
			"content": []any{map[string]any{"type": "output_text", "text": "I'll inspect the logs.", "annotations": []any{}}}},
		wireReasoning("rs_2"),
		map[string]any{"type": "message", "id": "msg_2", "status": "completed", "role": "assistant", "phase": "final_answer",
			"content": []any{map[string]any{"type": "output_text", "text": "Root cause: race.", "annotations": []any{}}}},
	}})
	require.NoError(t, err)
	llm := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(&responsesDoer{answer: string(answer)}))
	question := llms.TextParts(llms.ChatMessageTypeHuman, "Why did it fail?")
	resp, err := llm.GenerateContent(context.Background(), []llms.MessageContent{question}, llms.WithTools([]llms.Tool{astraTool()}))
	require.NoError(t, err)
	for _, part := range resp.Choices[0].Parts {
		require.Equal(t, "gpt-6-luna", part.(llms.TextContent).Reasoning.Model)
	}

	doer := &bodyDoer{}
	chat := newUnitLLM(t, WithModel("gpt-6-luna"), WithHTTPClient(doer))
	_, err = chat.GenerateContent(context.Background(), []llms.MessageContent{question, resp.Choices[0].Message(),
		llms.TextParts(llms.ChatMessageTypeHuman, "Thanks.")})
	require.NoError(t, err)
	require.Equal(t, "/v1/chat/completions", doer.path)
	var sent struct {
		Messages []map[string]any `json:"messages"`
	}
	require.NoError(t, json.Unmarshal(doer.body, &sent))
	require.Equal(t, []any{
		map[string]any{"type": "text", "text": "I'll inspect the logs."},
		map[string]any{"type": "text", "text": "Root cause: race."},
	}, sent.Messages[1]["content"])
}

func TestStopWordsAnInheritedModelCannotCarryAreReportedNotRefused(t *testing.T) {
	t.Parallel()

	doer := &bodyDoer{}
	llm := newUnitLLM(t, WithModel("gpt-6.2-mini"), WithHTTPClient(doer))
	resp, err := llm.GenerateContent(context.Background(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
		llms.WithTools([]llms.Tool{astraTool()}), llms.WithStopWords([]string{"END"}))
	require.NoError(t, err)
	require.Equal(t, "/v1/responses", doer.path)

	var body map[string]any
	require.NoError(t, json.Unmarshal(doer.body, &body))
	require.NotContains(t, body, "stop")
	var stop []llms.Warning
	for _, w := range resp.Warnings {
		if w.Option == "WithStopWords" {
			stop = append(stop, w)
		}
	}
	require.Len(t, stop, 1)
	require.Equal(t, llms.WarningInherit, stop[0].Kind)
	require.Equal(t, "END", stop[0].Asked)
	require.Empty(t, stop[0].Sent)
}

func TestServedByOpenAIIsWhereAToolTurnWithReasoningGoesToResponses(t *testing.T) {
	t.Parallel()

	for baseURL, served := range map[string]bool{
		"":                          true,
		"https://api.openai.com/v1": true,
		"https://litellm.example.com/openai_passthrough/v1":       true,
		"http://host.docker.internal:18089/openai_passthrough/v1": true,
		"https://gw.internal/litellm/openai_passthrough/v1":       true,
		"http://litellm-proxy:4000/openai_passthrough":            true,
		"https://litellm.example.com/openai/v1":                   false,
		"https://litellm.example.com":                             false,
		"https://openrouter.ai/api/v1":                            false,
		"https://openrouter.ai/openai_passthrough/v1":             false,
	} {
		require.Equal(t, served, ServedByOpenAI(baseURL), baseURL)
		path, _ := routedCall(t, baseURL, "gpt-6-luna", llms.WithTools([]llms.Tool{astraTool()}))
		require.Equal(t, served, strings.HasSuffix(path, "/responses"), "%q sent the tool turn to %s", baseURL, path)
	}
}

func TestTheResponsesRequestCarriesWhatTheChatRequestWould(t *testing.T) {
	t.Parallel()

	strict := astraTool()
	strict.Function.Strict = true
	extra := func(fields map[string]any) []llms.CallOption {
		return []llms.CallOption{lookupTool, llms.WithExtraBody(fields)}
	}
	var wantSchema any
	require.NoError(t, json.Unmarshal(objectSchema(), &wantSchema))
	for name, tc := range map[string]struct {
		client []Option
		opts   []llms.CallOption
		field  string
		want   any
	}{
		"JSON mode": {
			opts: []llms.CallOption{lookupTool, llms.WithJSONMode()}, field: "text",
			want: map[string]any{"format": map[string]any{"type": "json_object"}},
		},
		"a verbosity without a schema": {
			opts: []llms.CallOption{lookupTool, llms.WithVerbosity("low")}, field: "text",
			want: map[string]any{"verbosity": "low"},
		},
		"a function given the older way": {
			opts: []llms.CallOption{llms.WithFunctions([]llms.FunctionDefinition{*astraTool().Function})}, field: "tools",
			want: []any{map[string]any{
				"type": "function", "name": "lookup", "strict": false,
				"parameters": map[string]any{"type": "object", "properties": map[string]any{}},
			}},
		},
		"a strict tool": {
			opts: []llms.CallOption{llms.WithTools([]llms.Tool{strict})}, field: "tools",
			want: []any{map[string]any{
				"type": "function", "name": "lookup", "strict": true,
				"parameters": map[string]any{"type": "object", "properties": map[string]any{}},
			}},
		},
		"an effort of the reasoning object": {
			client: []Option{WithModernReasoningFormat()},
			opts:   []llms.CallOption{lookupTool, llms.WithReasoning(llms.ReasoningHigh, 0)}, field: "reasoning",
			want: map[string]any{"effort": "high"},
		},
		"a limit of the older field": {
			opts: []llms.CallOption{lookupTool, llms.WithMaxTokens(128), WithLegacyMaxTokensField()}, field: "max_output_tokens",
			want: float64(128),
		},
		"an extra body's verbosity": {
			opts: extra(map[string]any{"verbosity": "low"}), field: "text",
			want: map[string]any{"verbosity": "low"},
		},
		"an extra body's JSON mode beside its text field": {
			opts: extra(map[string]any{
				"response_format": map[string]any{"type": "json_object"}, "text": map[string]any{"verbosity": "high"}, "verbosity": "low",
			}), field: "text",
			want: map[string]any{"format": map[string]any{"type": "json_object"}, "verbosity": "high"},
		},
		"an extra body's schema": {
			opts: extra(map[string]any{"response_format": map[string]any{
				"type": "json_schema", "json_schema": map[string]any{"name": "result", "strict": true, "schema": objectSchema()},
			}}), field: "text",
			want: map[string]any{"format": map[string]any{"type": "json_schema", "name": "result", "strict": true, "schema": wantSchema}},
		},
		"an extra body's change to the schema asked for": {
			opts: append(extra(map[string]any{"response_format": map[string]any{"json_schema": map[string]any{"strict": false}}}),
				answerSchema()), field: "text",
			want: map[string]any{"format": map[string]any{"type": "json_schema", "name": "answer", "strict": false, "schema": wantSchema}},
		},
		"an extra body's effort in the library's type": {
			opts: extra(map[string]any{"reasoning_effort": llms.ReasoningHigh}), field: "reasoning",
			want: map[string]any{"effort": "high"},
		},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			doer := &bodyDoer{content: `{"answer":"42"}`}
			llm := newUnitLLM(t, append(tc.client, WithModel("gpt-6-luna"), WithHTTPClient(doer))...)
			resp, err := llm.GenerateContent(t.Context(),
				[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, tc.opts...)
			require.NoError(t, err)
			require.Empty(t, resp.Warnings)

			require.Equal(t, "/v1/responses", doer.path)
			var body map[string]any
			require.NoError(t, json.Unmarshal(doer.body, &body))
			require.Equal(t, tc.want, body[tc.field])
		})
	}
}

func TestTheResponsesRequestNamesEveryFieldItLacks(t *testing.T) {
	t.Parallel()

	llm := newUnitLLM(t, WithModel("gpt-5.6-cyber"), WithHTTPClient(&bodyDoer{}))
	resp, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
		llms.WithReasoningDisabled(), llms.WithFrequencyPenalty(0.5), llms.WithPresencePenalty(0.4),
		llms.WithLogProbs(true), llms.WithWebSearch(&llms.WebSearchOptions{SearchContextSize: "low"}))
	require.NoError(t, err)

	dropped := map[string]string{}
	for _, w := range resp.Warnings {
		if w.Kind == llms.WarningDrop {
			dropped[w.Option] = w.Asked
		}
	}
	require.Equal(t, map[string]string{
		"WithFrequencyPenalty": "0.5", "WithPresencePenalty": "0.4", "WithLogProbs": "true", "WithWebSearch": "set",
	}, dropped)
}

func TestResponsesTakesTheTurnsChatCompletionsTakes(t *testing.T) {
	t.Parallel()

	input, err := responsesInput([]llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeGeneric, "hi"),
		{Role: llms.ChatMessageTypeHuman, Parts: []llms.ContentPart{llms.BinaryPart("IMAGE/PNG", []byte("png"))}},
	})
	require.NoError(t, err)
	require.Equal(t, []any{
		openaiclient.ResponsesMessage{Type: "message", Role: RoleUser, Content: "hi"},
		openaiclient.ResponsesMessage{Type: "message", Role: RoleUser, Content: []openaiclient.ResponsesInputPart{
			{Type: "input_image", ImageURL: "data:IMAGE/PNG;base64,cG5n"},
		}},
	}, input)

	_, err = responsesInput([]llms.MessageContent{{Role: llms.ChatMessageTypeHuman, Parts: []llms.ContentPart{
		llms.TextPart("hi"), llms.ToolCall{ID: "c1", FunctionCall: &llms.FunctionCall{Name: "lookup"}},
	}}})
	require.ErrorIs(t, err, ErrUnsupportedContentType)

	_, err = responsesInput([]llms.MessageContent{{Role: llms.ChatMessageTypeHuman, Parts: []llms.ContentPart{
		llms.TextPart("read it"), llms.BinaryPart("application/pdf", []byte("%PDF")),
	}}})
	require.ErrorIs(t, err, ErrUnsupportedContentType)
}

func TestTheLastTextOfAnAnswerIsTheFinalOne(t *testing.T) {
	t.Parallel()

	input, err := responsesInput([]llms.MessageContent{{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{
		llms.TextPart("let me see"), llms.TextPart(""), llms.TextPart("it is noon"),
	}}})
	require.NoError(t, err)
	require.Equal(t, []any{
		openaiclient.ResponsesMessage{Type: "message", Role: RoleAssistant, Content: "let me see", Phase: "commentary"},
		openaiclient.ResponsesMessage{Type: "message", Role: RoleAssistant, Content: "it is noon", Phase: "final_answer"},
	}, input)
}

func TestAThoughtGoesBackAfterTheCallItFollowed(t *testing.T) {
	t.Parallel()

	thought := func(id string, after int) *reasoning.ContentReasoning {
		return reasoning.FromBlocks([]reasoning.Block{{ID: id, Redacted: []byte("enc"), AfterToolCalls: after}})
	}
	call := func(id string) llms.ToolCall {
		return llms.ToolCall{ID: id, Type: "function", FunctionCall: &llms.FunctionCall{Name: "lookup", Arguments: "{}"}}
	}
	for name, tc := range map[string]struct {
		parts []llms.ContentPart
		want  []string
	}{
		"between two calls":          {[]llms.ContentPart{llms.TextContent{Reasoning: thought("rs", 1)}, call("a"), call("b")}, []string{"a", "rs", "b"}},
		"after more calls than went": {[]llms.ContentPart{llms.TextContent{Reasoning: thought("rs", 2)}, call("a")}, []string{"a", "rs"}},
	} {
		var order []string
		for _, item := range assistantItems(llms.MessageContent{Role: llms.ChatMessageTypeAI, Parts: tc.parts}) {
			switch item := item.(type) {
			case openaiclient.ResponsesFunctionCall:
				order = append(order, item.CallID)
			case openaiclient.ResponsesReasoningItem:
				order = append(order, item.ID)
			}
		}
		require.Equal(t, tc.want, order, name)
	}
}
