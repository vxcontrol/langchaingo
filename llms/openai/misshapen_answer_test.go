package openai

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/openai/internal/openaiclient"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

type heardStream struct {
	text, thought string
	calls         []string
	done          int
}

func (h *heardStream) hear(_ context.Context, chunk streaming.Chunk) error {
	switch chunk.Type {
	case streaming.ChunkTypeText:
		h.text += chunk.Content
	case streaming.ChunkTypeReasoning:
		h.thought += chunk.Reasoning.Content
	case streaming.ChunkTypeToolCall:
		h.calls = append(h.calls, chunk.ToolCall.Name+chunk.ToolCall.Arguments)
	case streaming.ChunkTypeDone:
		h.done++
	case streaming.ChunkTypeNone:
	}
	return nil
}

func answerTo(t *testing.T, body string, opts ...llms.CallOption) (*llms.ContentResponse, error) {
	t.Helper()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(srv.Close)
	llm, err := New(WithBaseURL(srv.URL), WithToken("token"), WithModel("my-local-model"))
	require.NoError(t, err)
	return llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, opts...)
}

func streamOf(deltas ...string) string {
	body := ""
	for _, delta := range deltas {
		body += `data: {"choices":[{"index":0,"delta":` + delta + "}]}\n\n"
	}
	return body + `data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}` + "\n\ndata: [DONE]\n\n"
}

func TestAWholeAnswerToAStreamingCallIsHeardAndReturned(t *testing.T) {
	t.Parallel()

	var heard heardStream
	resp, err := answerTo(t, "\n "+`{"id":"1","choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant",`+
		`"content":"looking","reasoning_content":"plan","tool_calls":[{"id":"c1","type":"function","function":{"name":"lookup","arguments":"{}"}}]}}]}`,
		llms.WithStreamingFunc(heard.hear))

	require.NoError(t, err)
	assert.Equal(t, "looking", resp.Choices[0].Content)
	require.Len(t, resp.Choices[0].ToolCalls, 1)
	assert.Equal(t, heardStream{text: "looking", thought: "plan", calls: []string{"lookup{}"}, done: 1}, heard)

	_, err = answerTo(t, `{"error":{"message":"overloaded","type":"server_error","code":"busy"}}`, llms.WithStreamingFunc(heard.hear))
	var refusal *llms.StreamError
	require.ErrorAs(t, err, &refusal)
	assert.Equal(t, llms.StreamError{Message: "overloaded", Type: "server_error", Code: "busy"}, *refusal)
}

func TestNullEntriesOfAnAnswerAreSkipped(t *testing.T) {
	t.Parallel()

	resp, err := answerTo(t, `{"id":"1","choices":[null,{"index":1,"finish_reason":"stop",`+
		`"message":{"role":"assistant","content":"kept","tool_calls":[null]}}]}`)

	require.NoError(t, err)
	require.Len(t, resp.Choices, 1)
	assert.Equal(t, "kept", resp.Choices[0].Content)
	assert.Empty(t, resp.Choices[0].ToolCalls)
}

func TestAStreamOutlivesADeltaOfAToolCallWithoutAName(t *testing.T) {
	t.Parallel()

	var heard heardStream
	resp, err := answerTo(t, `data: {"choices":[{"index":0,"delta":{"content":"hello"}}]}

data: {"choices":[{"index":0,"delta":{"tool_calls":[{}]}}]}

data: {"choices":[{"index":0,"delta":{"content":" world","tool_calls":[{"index":0,"id":"c1","function":{"name":"lookup","arguments":"{}"}}]}}]}

data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}

data: {"choices":[],"usage":{}}

data: [DONE]

`, llms.WithStreamingFunc(heard.hear))

	require.NoError(t, err)
	assert.Equal(t, "hello world", resp.Choices[0].Content)
	require.Len(t, resp.Choices[0].ToolCalls, 1)
	assert.Equal(t, 10, resp.Choices[0].GenerationInfo["TotalTokens"], "an empty usage does not erase the counts")
	assert.Equal(t, heardStream{text: "hello world", calls: []string{"lookup{}"}, done: 1}, heard)
}

func TestALegacyFunctionCallStreams(t *testing.T) {
	t.Parallel()

	var heard heardStream
	resp, err := answerTo(t, `data: {"choices":[{"index":0,"delta":{"function_call":{"name":"lookup","arguments":"{}"}}}]}

data: {"choices":[{"index":0,"delta":{},"finish_reason":"function_call"}]}

data: [DONE]

`, llms.WithStreamingFunc(heard.hear))

	require.NoError(t, err)
	require.NotNil(t, resp.Choices[0].FuncCall)
	assert.Equal(t, "lookup", resp.Choices[0].FuncCall.Name)
}

func TestToolArgumentsComeAsAnObjectOrAString(t *testing.T) {
	t.Parallel()

	const call = `{"index":0,"id":"c1","type":"function","function":{"name":"lookup","arguments":{"city":"Paris"}}}`
	whole, err := answerTo(t, `{"choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant","content":"looking","tool_calls":[`+call+`]}}]}`)
	require.NoError(t, err)
	var heard heardStream
	streamed, err := answerTo(t, `data: {"choices":[{"index":0,"delta":{"content":"looking","tool_calls":[`+call+`]}}]}

data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}

data: [DONE]

`, llms.WithStreamingFunc(heard.hear))
	require.NoError(t, err)

	for _, resp := range []*llms.ContentResponse{whole, streamed} {
		assert.Equal(t, "looking", resp.Choices[0].Content)
		require.Len(t, resp.Choices[0].ToolCalls, 1)
		assert.JSONEq(t, `{"city":"Paris"}`, resp.Choices[0].ToolCalls[0].FunctionCall.Arguments)
	}
}

func TestACallWithoutArgumentsComesBackWithAnEmptyObjectUnlessItWasCut(t *testing.T) {
	t.Parallel()

	const (
		call = `"tool_calls":[{"index":0,"id":"c1","function":{"name":"lookup"ARGS}},{"index":1,"id":"c2","function":{"name":"lookup"ARGS}}]`
		item = `{"type":"function_call","id":"fc_1","call_id":"c1","name":"lookup"ARGS}`
		done = `data: {"type":"response.completed","response":{"status":"completed","output":[]}}` + "\n\n"
	)
	for manner, tc := range map[string]struct{ model, body, want string }{
		"whole":                 {"gpt-4.1", `{"choices":[{"index":0,"message":{` + call + `},"finish_reason":"tool_calls"}]}`, "{}"},
		"streamed":              {"gpt-4.1", `data: {"choices":[{"index":0,"delta":{` + call + `},"finish_reason":"tool_calls"}]}` + "\n\n", "{}"},
		"without a reason":      {"gpt-4.1", `{"choices":[{"index":0,"message":{` + call + `}}]}`, "{}"},
		"an older call":         {"gpt-4.1", `{"choices":[{"index":0,"message":{"function_call":{"name":"lookup"ARGS}},"finish_reason":"function_call"}]}`, "{}"},
		"whole on Responses":    {"gpt-6-luna", `{"status":"completed","output":[` + item + `]}`, "{}"},
		"streamed on Responses": {"gpt-6-luna", `data: {"type":"response.output_item.done","item":` + item + "}\n\n" + done, "{}"},
		"cut by the limit":      {"gpt-4.1", `{"choices":[{"index":0,"message":{` + call + `},"finish_reason":"length"}]}`, ""},
		"cut by a filter":       {"gpt-4.1", `{"choices":[{"index":0,"message":{` + call + `},"finish_reason":"content_filter"}]}`, ""},
		"cut on Responses": {
			"gpt-6-luna", `{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[` + item + `]}`, "",
		},
	} {
		for _, arguments := range []string{``, `,"arguments":""`, `,"arguments":null`} {
			t.Run(manner+" "+arguments, func(t *testing.T) {
				t.Parallel()

				opts := []llms.CallOption{lookupTool}
				if strings.HasPrefix(tc.body, "data:") {
					opts = append(opts, llms.WithStreamingFunc(new(heardStream).hear))
				}
				doer := cannedDoer(strings.ReplaceAll(tc.body, "ARGS", arguments))
				resp, err := newUnitLLM(t, WithModel(tc.model), WithHTTPClient(doer)).
					GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, opts...)
				require.NoError(t, err)

				choice := resp.Choices[0]
				got := []string{choice.FuncCall.Arguments}
				for _, call := range choice.ToolCalls {
					got = append(got, call.FunctionCall.Arguments)
				}
				for _, part := range choice.Parts {
					got = append(got, part.(llms.ToolCall).FunctionCall.Arguments)
				}
				for _, arguments := range got {
					assert.Equal(t, tc.want, arguments)
				}
			})
		}
	}
}

func TestACallNamedInEveryChunkKeepsItsArguments(t *testing.T) {
	t.Parallel()

	for numbering, index := range map[string]string{"numbered": `"index":0,`, "not numbered": ""} {
		for manner, chunks := range map[string][]string{
			"piece by piece":       {`{\"city\":`, `\"Paris\"`, `}`, ``},
			"all of it so far":     {`{\"ci`, `{\"city\":\"Pa`, `{\"city\":\"Paris\"}`},
			"the whole call twice": {`{\"city\":\"Paris\"}`, `{\"city\":\"Paris\"}`},
		} {
			t.Run(numbering+" "+manner, func(t *testing.T) {
				t.Parallel()

				body := ""
				for _, arguments := range chunks {
					body += `data: {"choices":[{"index":0,"delta":{"tool_calls":[{` + index +
						`"id":"c1","type":"function","function":{"name":"lookup","arguments":"` + arguments + `"}}]}}]}` + "\n\n"
				}
				body += `data: {"choices":[{"index":0,"delta":{"tool_calls":[{` + strings.Replace(index, "0", "1", 1) +
					`"id":"c2","type":"function","function":{"name":"lookup","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}` +
					"\n\ndata: [DONE]\n\n"
				var heard heardStream
				resp, err := answerTo(t, body, llms.WithStreamingFunc(heard.hear))

				require.NoError(t, err)
				require.Len(t, resp.Choices[0].ToolCalls, 2)
				assert.Equal(t, `{"city":"Paris"}`, resp.Choices[0].ToolCalls[0].FunctionCall.Arguments)
				assert.Equal(t, `{}`, resp.Choices[0].ToolCalls[1].FunctionCall.Arguments)
			})
		}
	}
}

func TestAStreamKeepsEveryCallThatHasAnIDOrAName(t *testing.T) {
	t.Parallel()

	type calls = []openaiclient.StreamedToolCall
	call := func(id, name, arguments string) openaiclient.StreamedToolCall {
		return openaiclient.StreamedToolCall{ID: id, Function: openaiclient.ToolFunction{Name: name, Arguments: arguments}}
	}
	for name, tc := range map[string]struct {
		chunks, want calls
	}{
		"one id for two functions": {
			chunks: calls{call("c", "lookup", `{"a":1}`), call("c", "search", `{"b":2}`)},
			want:   calls{call("c", "lookup", `{"a":1}`), call("c", "search", `{"b":2}`)},
		},
		"no id": {
			chunks: calls{call("", "lookup", ""), call("", "", `{"a":`), call("", "", `1}`)},
			want:   calls{call("", "lookup", `{"a":1}`)},
		},
		"no id for two functions": {
			chunks: calls{call("", "lookup", `{"a":1}`), call("", "search", `{"b":2}`)},
			want:   calls{call("", "lookup", `{"a":1}`), call("", "search", `{"b":2}`)},
		},
		"no id for two calls of one function": {
			chunks: calls{call("", "lookup", `{"a":1}`), call("", "lookup", `{"a":2}`)},
			want:   calls{call("", "lookup", `{"a":1}`), call("", "lookup", `{"a":2}`)},
		},
		"no id and the name in every chunk": {
			chunks: calls{call("", "lookup", `{"a":`), call("", "lookup", `{"a":1}`)},
			want:   calls{call("", "lookup", `{"a":1}`)},
		},
		"the name after the id": {
			chunks: calls{call("c1", "", ""), call("", "lookup", `{"a":`), call("", "", `1}`), call("c2", "", ""), call("c2", "lookup", `{"a":2}`)},
			want:   calls{call("c1", "lookup", `{"a":1}`), call("c2", "lookup", `{"a":2}`)},
		},
		"the id after the name": {
			chunks: calls{call("", "lookup", ""), call("c1", "", `{"a":1}`)},
			want:   calls{call("c1", "lookup", `{"a":1}`)},
		},
		"another id in every chunk and the name in the first": {
			chunks: calls{call("x1", "lookup", ""), call("x2", "", `{"a":`), call("x3", "", `1}`)},
			want:   calls{call("x1", "lookup", `{"a":1}`)},
		},
		"the id in the first chunk, the name in each, a piece that repeats the beginning": {
			chunks: calls{call("c1", "lookup", `{"a":`), call("", "lookup", `{"a":1}}`)},
			want:   calls{call("c1", "lookup", `{"a":{"a":1}}`)},
		},
		"an id and no name": {
			chunks: calls{call("c1", "", `{"a":1}`)},
			want:   calls{call("c1", "", `{"a":1}`)},
		},
		"neither": {chunks: calls{call("", "", `{"a":1}`)}, want: calls{}},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			var deltas []string
			for _, chunk := range tc.chunks {
				raw, err := json.Marshal(openaiclient.StreamedChatResponseChunkDelta{ToolCalls: []*openaiclient.StreamedToolCall{&chunk}})
				require.NoError(t, err)
				deltas = append(deltas, string(raw))
			}
			resp, err := answerTo(t, streamOf(deltas...), llms.WithStreamingFunc(new(heardStream).hear))
			require.NoError(t, err)

			got, made := make(calls, 0, len(resp.Choices[0].ToolCalls)), map[string]bool{}
			for _, arrived := range resp.Choices[0].ToolCalls {
				id := arrived.ID
				if madeCallID.MatchString(id) {
					assert.False(t, made[id], "two calls under one made id")
					made[id], id = true, ""
				}
				got = append(got, call(id, arrived.FunctionCall.Name, arrived.FunctionCall.Arguments))
			}
			assert.Equal(t, tc.want, got)
		})
	}
}

var madeCallID = regexp.MustCompile(`^call_[0-9a-f]{24}$`)

func TestACallTheServerLeftUnnamedCanBeAnswered(t *testing.T) {
	t.Parallel()

	const call = `"function":{"name":"lookup","arguments":"{}"}`
	for name, answer := range map[string]string{
		"whole":                  `{"choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant","tool_calls":[{` + call + `},{` + call + `}]}}]}`,
		"whole, an empty id":     `{"choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant","tool_calls":[{"id":"","type":"function",` + call + `}]}}]}`,
		"streamed":               streamOf(`{"tool_calls":[{"index":0,`+call+`}]}`, `{"tool_calls":[{"index":1,`+call+`}]}`),
		"streamed, a null id":    streamOf(`{"tool_calls":[{"index":0,"id":null,"type":"function",` + call + `}]}`),
		"streamed without index": streamOf(`{"tool_calls":[{` + call + `}]}`),
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			var opts []llms.CallOption
			if strings.HasPrefix(name, "streamed") {
				opts = append(opts, llms.WithStreamingFunc(new(heardStream).hear))
			}
			resp, err := answerTo(t, answer, opts...)
			require.NoError(t, err)

			history := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi"), resp.Choices[0].Message()}
			for _, made := range resp.Choices[0].ToolCalls {
				assert.Regexp(t, madeCallID, made.ID)
				history = append(history, llms.MessageContent{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{
					llms.ToolCallResponse{ToolCallID: made.ID, Name: "lookup", Content: "found"},
				}})
			}
			next := &bodyDoer{}
			_, err = newUnitLLM(t, WithBaseURL("http://localhost:8080/v1"), WithModel("my-local-model"), WithHTTPClient(next)).
				GenerateContent(t.Context(), history)
			require.NoError(t, err)

			var sent struct {
				Messages []struct {
					ToolCalls  []struct{ ID, Type string } `json:"tool_calls"`
					ToolCallID string                      `json:"tool_call_id"`
				} `json:"messages"`
			}
			require.NoError(t, json.Unmarshal(next.body, &sent))
			require.Len(t, sent.Messages, len(history))
			require.Len(t, sent.Messages[1].ToolCalls, len(history)-2)
			for i, made := range sent.Messages[1].ToolCalls {
				assert.Equal(t, "function", made.Type)
				assert.Equal(t, made.ID, sent.Messages[i+2].ToolCallID)
			}
		})
	}
}

func TestAMistypedFieldCostsAWholeAnswerOnlyItself(t *testing.T) {
	t.Parallel()

	const message = `"message":{"role":"assistant","content":"sixty rooms"}`
	for name, answer := range map[string]string{
		"a time with a fraction": `{"created":1766530000.25,"choices":[{` + message + `,"finish_reason":"stop"}]}`,
		"a count as text":        `{"choices":[{` + message + `,"finish_reason":"stop"}],"usage":{"prompt_tokens":"7","completion_tokens":3}}`,
		"a refusal that is not":  `{"choices":[{"message":{"refusal":false,"role":"assistant","content":"sixty rooms"},"finish_reason":"stop"}]}`,
		"an index as text":       `{"choices":[{"index":"0",` + message + `,"finish_reason":"stop"}]}`,
	} {
		resp, err := answerTo(t, answer)
		require.NoError(t, err, name)
		assert.Equal(t, "sixty rooms", resp.Choices[0].Content, name)
		assert.Equal(t, "stop", resp.Choices[0].StopReason, name)
	}
	for name, answer := range map[string]string{
		"a call that cannot be read":  `{"choices":[{"message":{"refusal":false,"content":"","tool_calls":"lookup"},"finish_reason":"tool_calls"}]}`,
		"no choices that can be read": `{"choices":"sixty rooms"}`,
		"a message that is a text":    `{"choices":[{"message":"sixty rooms","finish_reason":"stop"}]}`,
		"a call without a name":       `{"choices":[{"message":{"content":"","tool_calls":[{"id":123,"function":{"arguments":"{}"}}]},"finish_reason":"tool_calls"}]}`,
	} {
		_, err := answerTo(t, answer)
		require.ErrorContains(t, err, "error decoding response", name)
	}
}

var callsUnderOneNumber = map[string]struct {
	deltas []string
	want   []llms.FunctionCall
}{
	"three ids": {
		[]string{
			`{"tool_calls":[{"index":0,"id":"c1","function":{"name":"lookup","arguments":"{\"a\":"}}]}`,
			`{"tool_calls":[{"index":0,"function":{"arguments":"1}"}}]}`,
			`{"tool_calls":[{"index":0,"id":"c2","function":{"name":"lookup","arguments":"{\"a\":"}}]}`,
			`{"tool_calls":[{"index":0,"function":{"arguments":"2}"}}]}`,
			`{"tool_calls":[{"index":0,"id":"c3","function":{"name":"search","arguments":"{}"}}]}`,
		},
		[]llms.FunctionCall{{Name: "lookup", Arguments: `{"a":1}`}, {Name: "lookup", Arguments: `{"a":2}`}, {Name: "search", Arguments: `{}`}},
	},
	"two names without ids, in one delta": {
		[]string{`{"tool_calls":[{"index":0,"function":{"name":"lookup","arguments":"{}"}},{"index":0,"function":{"name":"search","arguments":"{}"}}]}`},
		[]llms.FunctionCall{{Name: "lookup", Arguments: `{}`}, {Name: "search", Arguments: `{}`}},
	},
	"a number that comes after": {
		[]string{
			`{"tool_calls":[{"index":0,"id":"c1","function":{"name":"lookup","arguments":"{}"}}]}`,
			`{"tool_calls":[{"index":0,"id":"c2","function":{"name":"search","arguments":"{}"}}]}`,
			`{"tool_calls":[{"index":1,"id":"c3","function":{"name":"fetch","arguments":"{}"}}]}`,
		},
		[]llms.FunctionCall{{Name: "lookup", Arguments: `{}`}, {Name: "search", Arguments: `{}`}, {Name: "fetch", Arguments: `{}`}},
	},
	"the same call twice in one delta without numbers": {
		[]string{`{"tool_calls":[{"function":{"name":"now","arguments":"{}"}},{"function":{"name":"now","arguments":"{}"}}]}`},
		[]llms.FunctionCall{{Name: "now", Arguments: `{}`}, {Name: "now", Arguments: `{}`}},
	},
	"one function twice under one number and no ids": {
		[]string{
			`{"tool_calls":[{"index":0,"function":{"name":"lookup","arguments":"{\"a\":1}"}}]}`,
			`{"tool_calls":[{"index":0,"function":{"name":"lookup","arguments":"{\"a\":2}"}}]}`,
		},
		[]llms.FunctionCall{{Name: "lookup", Arguments: `{"a":1}`}, {Name: "lookup", Arguments: `{"a":2}`}},
	},
	"a call told again from its start under another id": {
		[]string{
			`{"tool_calls":[{"index":0,"id":"x1","function":{"name":"lookup","arguments":"{\"a\":1"}}]}`,
			`{"tool_calls":[{"index":0,"id":"x2","function":{"name":"lookup","arguments":"{\"a\":12}"}}]}`,
		},
		[]llms.FunctionCall{{Name: "lookup", Arguments: `{"a":12}`}},
	},
	"every piece of a call under an id of its own": {
		[]string{
			`{"tool_calls":[{"index":0,"id":"x2","function":{"name":"lookup","arguments":"{\"a\""}}]}`,
			`{"tool_calls":[{"index":0,"id":"x3","function":{"name":"lookup","arguments":":{}"}}]}`,
			`{"tool_calls":[{"index":0,"id":"x4","function":{"name":"lookup","arguments":"}"}}]}`,
		},
		[]llms.FunctionCall{{Name: "lookup", Arguments: `{"a":{}}`}},
	},
	"every piece under an id of its own, one an object and two blank": {
		[]string{
			`{"tool_calls":[{"index":0,"id":"x1","function":{"name":"lookup","arguments":"{\"a\":"}}]}`,
			`{"tool_calls":[{"index":0,"id":"x2","function":{"name":"lookup","arguments":""}}]}`,
			`{"tool_calls":[{"index":0,"id":"x3","function":{"name":"lookup","arguments":"{\"b\":1}"}}]}`,
			`{"tool_calls":[{"index":0,"id":"x4","function":{"name":"lookup","arguments":"}"}}]}`,
			`{"tool_calls":[{"index":0,"id":"x5","function":{"name":"lookup","arguments":""}}]}`,
		},
		[]llms.FunctionCall{{Name: "lookup", Arguments: `{"a":{"b":1}}`}},
	},
	"arguments that are no JSON, every piece under an id of its own": {
		[]string{
			`{"tool_calls":[{"index":0,"id":"x1","function":{"name":"search","arguments":"{\"p\":\"\\d"}}]}`,
			`{"tool_calls":[{"index":0,"id":"x2","function":{"name":"search","arguments":"+\"}"}}]}`,
		},
		[]llms.FunctionCall{{Name: "search", Arguments: `{"p":"\d+"}`}},
	},
	"one function twice under one number, the first with arguments that are no JSON": {
		[]string{
			`{"tool_calls":[{"index":0,"id":"c1","function":{"name":"search","arguments":"{\"p\":\"\\d\"}"}}]}`,
			`{"tool_calls":[{"index":0,"id":"c2","function":{"name":"search","arguments":"{\"p\":\"x\"}"}}]}`,
		},
		[]llms.FunctionCall{{Name: "search", Arguments: `{"p":"\d"}`}, {Name: "search", Arguments: `{"p":"x"}`}},
	},
	"one function twice under one number, the first left open, each with one id for its pieces": {
		[]string{
			`{"tool_calls":[{"index":0,"id":"c1","function":{"name":"lookup","arguments":"{\"a\":"}}]}`,
			`{"tool_calls":[{"index":0,"id":"c1","function":{"name":"lookup","arguments":"1"}}]}`,
			`{"tool_calls":[{"index":0,"id":"c2","function":{"name":"lookup","arguments":"{\"a\":"}}]}`,
			`{"tool_calls":[{"index":0,"id":"c2","function":{"name":"lookup","arguments":"2}"}}]}`,
		},
		[]llms.FunctionCall{{Name: "lookup", Arguments: `{"a":1`}, {Name: "lookup", Arguments: `{"a":2}`}},
	},
	"one function twice under one number and its own id, a line end behind the first": {
		[]string{
			`{"tool_calls":[{"index":0,"id":"c1","function":{"name":"lookup","arguments":"{\"a\":1}\n"}}]}`,
			`{"tool_calls":[{"index":0,"id":"c2","function":{"name":"lookup","arguments":"{\"a\":2}"}}]}`,
		},
		[]llms.FunctionCall{{Name: "lookup", Arguments: "{\"a\":1}\n"}, {Name: "lookup", Arguments: `{"a":2}`}},
	},
	"another function after a call left open under one number": {
		[]string{
			`{"tool_calls":[{"index":0,"id":"c1","function":{"name":"now","arguments":"{\"tz\":"}}]}`,
			`{"tool_calls":[{"index":0,"id":"c2","function":{"name":"lookup","arguments":"{\"a\":1}"}}]}`,
		},
		[]llms.FunctionCall{{Name: "now", Arguments: `{"tz":`}, {Name: "lookup", Arguments: `{"a":1}`}},
	},
	"two whole calls alike under one number and their own ids": {
		[]string{
			`{"tool_calls":[{"index":0,"id":"c1","function":{"name":"lookup","arguments":"{\"a\":1}"}}]}`,
			`{"tool_calls":[{"index":0,"id":"c2","function":{"name":"lookup","arguments":"{\"a\":1}"}}]}`,
		},
		[]llms.FunctionCall{{Name: "lookup", Arguments: `{"a":1}`}, {Name: "lookup", Arguments: `{"a":1}`}},
	},
	"one without arguments before one of the same function, under one number and their own ids": {
		[]string{
			`{"tool_calls":[{"index":0,"id":"c1","function":{"name":"now","arguments":""}}]}`,
			`{"tool_calls":[{"index":0,"id":"c2","function":{"name":"now","arguments":"{\"tz\":\"UTC\"}"}}]}`,
		},
		[]llms.FunctionCall{{Name: "now", Arguments: `{}`}, {Name: "now", Arguments: `{"tz":"UTC"}`}},
	},
	"one without arguments after a whole one of the same function, under one number and their own ids": {
		[]string{
			`{"tool_calls":[{"index":0,"id":"c1","function":{"name":"now","arguments":"{\"tz\":\"UTC\"}"}}]}`,
			`{"tool_calls":[{"index":0,"id":"c2","function":{"name":"now","arguments":""}}]}`,
		},
		[]llms.FunctionCall{{Name: "now", Arguments: `{"tz":"UTC"}`}, {Name: "now", Arguments: `{}`}},
	},
	"the pieces of one call in one delta without numbers": {
		[]string{`{"tool_calls":[{"id":"c1","function":{"name":"lookup","arguments":"{\"a\":"}},{"id":"c1","function":{"name":"lookup","arguments":"1}"}}]}`},
		[]llms.FunctionCall{{Name: "lookup", Arguments: `{"a":1}`}},
	},
	"a call without arguments twice in one delta without numbers": {
		[]string{`{"tool_calls":[{"function":{"name":"now","arguments":""}},{"function":{"name":"now","arguments":""}}]}`},
		[]llms.FunctionCall{{Name: "now", Arguments: `{}`}, {Name: "now", Arguments: `{}`}},
	},
	"a call opened without arguments in one delta without numbers": {
		[]string{`{"tool_calls":[{"id":"c1","function":{"name":"now","arguments":""}},{"id":"c1","function":{"name":"now","arguments":"{}"}}]}`},
		[]llms.FunctionCall{{Name: "now", Arguments: `{}`}},
	},
	"the last number first": {
		[]string{
			`{"tool_calls":[{"index":1,"id":"c2","function":{"name":"search","arguments":"{}"}}]}`,
			`{"tool_calls":[{"index":0,"id":"c1","function":{"name":"lookup","arguments":"{}"}}]}`,
		},
		[]llms.FunctionCall{{Name: "lookup", Arguments: `{}`}, {Name: "search", Arguments: `{}`}},
	},
}

func TestCallsUnderOneNumberStandBesideEachOther(t *testing.T) {
	t.Parallel()

	for name, tc := range callsUnderOneNumber {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			resp, err := answerTo(t, streamOf(tc.deltas...), llms.WithStreamingFunc(new(heardStream).hear))
			require.NoError(t, err)

			var got []llms.FunctionCall
			for _, call := range resp.Choices[0].ToolCalls {
				got = append(got, *call.FunctionCall)
			}
			assert.Equal(t, tc.want, got)
		})
	}
}

func TestANameThatComesAfterItsIDReachesANumberedCall(t *testing.T) {
	t.Parallel()

	var heard heardStream
	resp, err := answerTo(t, streamOf(
		`{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"arguments":""}}]}`,
		`{"tool_calls":[{"index":1,"function":{"name":"search"}}]}`,
		`{"tool_calls":[{"index":0,"function":{"name":"lookup"}}]}`,
		`{"tool_calls":[{"index":0,"id":"c1","function":{"arguments":"{\"a\":1}"}}]}`,
		`{"tool_calls":[{"index":1,"function":{"arguments":"{\"b\":2}"}}]}`,
	), llms.WithStreamingFunc(heard.hear))

	require.NoError(t, err)
	require.Len(t, resp.Choices[0].ToolCalls, 2)
	assert.Equal(t, llms.ToolCall{ID: "c1", Type: "function", FunctionCall: &llms.FunctionCall{Name: "lookup", Arguments: `{"a":1}`}},
		resp.Choices[0].ToolCalls[0])
	assert.Equal(t, &llms.FunctionCall{Name: "search", Arguments: `{"b":2}`}, resp.Choices[0].ToolCalls[1].FunctionCall)
	assert.Equal(t, []string{"lookup", `lookup{"a":1}`, `search{"b":2}`}, heard.calls)
}

func TestAListenerHearsTheCallThatIsReturned(t *testing.T) {
	t.Parallel()

	const whole = `{"choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant","tool_calls":[` +
		`{"type":"function","function":{"name":"lookup","arguments":"{\"city\":\"Paris\"}"}}]}}]}`
	for name, answer := range map[string]string{
		"a whole answer without an id": whole,
		"a stream without an id": streamOf(
			`{"tool_calls":[{"index":0,"function":{"name":"lookup","arguments":"{\"city\":"}}]}`,
			`{"tool_calls":[{"index":0,"function":{"arguments":"\"Paris\"}"}}]}`),
		"an id that comes with the second piece": streamOf(
			`{"tool_calls":[{"index":0,"function":{"name":"lookup","arguments":"{\"city\":"}}]}`,
			`{"tool_calls":[{"index":0,"id":"c1","function":{"arguments":"\"Paris\"}"}}]}`),
		"arguments that come whole each time": streamOf(
			`{"tool_calls":[{"index":0,"id":"c1","function":{"name":"lookup","arguments":"{\"ci"}}]}`,
			`{"tool_calls":[{"index":0,"id":"c1","function":{"name":"lookup","arguments":"{\"city\":\"Paris\"}"}}]}`),
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			var heard streaming.ToolCall
			resp, err := answerTo(t, answer, llms.WithStreamingFunc(func(_ context.Context, chunk streaming.Chunk) error {
				if chunk.Type == streaming.ChunkTypeToolCall {
					streaming.AppendToolCall(chunk.ToolCall, &heard)
				}
				return nil
			}))

			require.NoError(t, err)
			require.Len(t, resp.Choices[0].ToolCalls, 1)
			call := resp.Choices[0].ToolCalls[0]
			assert.JSONEq(t, `{"city":"Paris"}`, call.FunctionCall.Arguments)
			assert.Equal(t, streaming.NewToolCall(call.ID, "lookup", call.FunctionCall.Arguments), heard)
		})
	}
}

func TestAnErrorEventKeepsTheUsageItCarries(t *testing.T) {
	t.Parallel()

	resp, err := answerTo(t, `data: {"choices":[{"index":0,"delta":{"content":"sixty"}}]}`+"\n\n"+
		`data: {"error":{"message":"overloaded","type":"server_error"},"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}`+"\n\n",
		llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))

	require.ErrorIs(t, err, llms.ErrStreamFailed)
	require.NotNil(t, resp)
	assert.Equal(t, 7, resp.Choices[0].GenerationInfo["PromptTokens"])
	assert.Empty(t, resp.Warnings, "the counts came")
}

func TestAnErrorSentAsAWholeAnswerEndsTheStream(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"gpt-4.1", "gpt-6-luna"} {
		var heard heardStream
		llm := newUnitLLM(t, WithModel(model), WithHTTPClient(&responsesDoer{answer: `{"error":{"message":"overloaded","type":"server_error"}}`}))
		_, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
			lookupTool, llms.WithStreamingFunc(heard.hear))

		require.ErrorIs(t, err, llms.ErrStreamFailed, model)
		assert.Equal(t, 1, heard.done, model)
	}
}

func TestEventsJoinedOnOneLineAreAllRead(t *testing.T) {
	t.Parallel()

	const (
		one = `{"choices":[{"index":0,"delta":{"content":"sixty data: {"}}]}`
		two = `{"choices":[{"index":0,"delta":{"content":"} rooms"},"finish_reason":"stop"}]}`
	)
	for name, line := range map[string]string{
		"side by side":           one + two,
		"with their field names": one + "data: " + two,
		"with the closing mark":  one + " data:" + two + "data: [DONE]",
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			var heard heardStream
			resp, err := answerTo(t, "data: "+line+"\n\n", llms.WithStreamingFunc(heard.hear))

			require.NoError(t, err)
			assert.Equal(t, "sixty data: {} rooms", resp.Choices[0].Content)
			assert.Equal(t, "sixty data: {} rooms", heard.text)
		})
	}
}

func TestAStreamOfBareJSONLinesIsNoWholeAnswer(t *testing.T) {
	t.Parallel()

	const lines = `{"choices":[{"index":0,"delta":{"content":"sixty rooms"}}]}` + "\n" +
		`{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}` + "\n"
	for name, opts := range map[string][]llms.CallOption{
		"streaming": {llms.WithStreamingFunc(new(heardStream).hear)}, "whole": nil,
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			resp, err := answerTo(t, lines, opts...)

			require.ErrorIs(t, err, openaiclient.ErrEmptyResponse)
			assert.Nil(t, resp)
		})
	}

	resp, err := answerTo(t, `{"choices":[{"index":0,"message":{"role":"assistant","content":"sixty rooms"},"delta":{},"finish_reason":"stop"}]}`)
	require.NoError(t, err)
	assert.Equal(t, "sixty rooms", resp.Choices[0].Content)
}

func TestAnErrorOfOneChoiceInAStreamKeepsItsNames(t *testing.T) {
	t.Parallel()

	var heard heardStream
	resp, err := answerTo(t, `data: {"choices":[{"index":0,"delta":{"content":"half"}}]}

data: {"choices":[{"index":0,"delta":{},"finish_reason":"error","error":{"message":"provider went away","type":"server_error","code":502}}]}

`, llms.WithStreamingFunc(heard.hear))

	var failure *llms.StreamError
	require.ErrorAs(t, err, &failure)
	assert.Equal(t, llms.StreamError{Message: "provider went away", Type: "server_error", Code: "502"}, *failure)
	assert.Equal(t, "half", resp.Choices[0].Content)
}

func TestAFieldOfAnotherTypeCostsOnlyItself(t *testing.T) {
	t.Parallel()

	const finished = `,"finish_reason":"stop"}]}`
	for name, chunk := range map[string]string{
		"created":              `{"created":"123","choices":[{"index":0,"delta":{"content":"sixty rooms"}` + finished,
		"index":                `{"choices":[{"index":"0","delta":{"content":"sixty rooms"}` + finished,
		"usage":                `{"usage":{"prompt_tokens":"7"},"choices":[{"index":0,"delta":{"content":"sixty rooms"}` + finished,
		"index of a tool call": `{"choices":[{"index":0,"delta":{"content":"sixty rooms","tool_calls":[{"index":"0"}]}` + finished,
		"name of a tool":       `{"choices":[{"index":0,"delta":{"tool_calls":[{"function":{"name":5}}],"content":"sixty rooms"}` + finished,
		"function of a call":   `{"choices":[{"index":0,"delta":{"tool_calls":[{"function":"lookup"}],"content":"sixty rooms"}` + finished,
		"refusal":              `{"choices":[{"index":0,"delta":{"refusal":false,"content":"sixty rooms"}` + finished,
		"part of the content": `{"choices":[{"index":0,"delta":{"content":[{"type":"thinking","thinking":"plan"},` +
			`{"type":"text","text":"sixty rooms"}]}` + finished,
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			var heard heardStream
			resp, err := answerTo(t, "data: "+chunk+"\n\n", llms.WithStreamingFunc(heard.hear))

			require.NoError(t, err)
			assert.Equal(t, "sixty rooms", resp.Choices[0].Content)
			assert.Equal(t, "sixty rooms", heard.text)
			assert.Empty(t, resp.Choices[0].ToolCalls)
		})
	}
}

func TestReasoningOfAnotherShapeCostsOnlyItself(t *testing.T) {
	t.Parallel()

	for _, field := range []string{"thinking_blocks", "reasoning_items"} {
		for _, shape := range []string{`{}`, `""`, `["r"]`} {
			message := `{"role":"assistant","` + field + `":` + shape + `,"content":"sixty rooms"}`
			for manner, body := range map[string]string{
				"whole":    `{"choices":[{"index":0,"message":` + message + `,"finish_reason":"stop"}]}`,
				"streamed": streamOf(message),
			} {
				t.Run(field+" "+shape+" "+manner, func(t *testing.T) {
					t.Parallel()

					var heard heardStream
					resp, err := answerTo(t, body, llms.WithStreamingFunc(heard.hear))

					require.NoError(t, err)
					assert.Equal(t, "sixty rooms", resp.Choices[0].Content)
					assert.Equal(t, "sixty rooms", heard.text)
					assert.True(t, resp.Choices[0].Reasoning.IsEmpty())
				})
			}
		}
	}
}

func TestContentOfAnUnknownShapeIsNoEmptyAnswer(t *testing.T) {
	t.Parallel()

	for name, content := range map[string]string{"an object": `{"text":"rooms"}`, "a list of strings": `["rooms"]`, "a number": `60`} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			resp, err := answerTo(t, streamOf(`{"content":"sixty "}`, `{"content":`+content+`}`),
				llms.WithStreamingFunc(new(heardStream).hear))
			require.ErrorIs(t, err, llms.ErrStreamFailed)
			assert.Equal(t, "sixty ", resp.Choices[0].Content)

			_, err = answerTo(t, `{"choices":[{"index":0,"message":{"role":"assistant","content":`+content+`},"finish_reason":"stop"}]}`)
			require.ErrorContains(t, err, "decoding")
		})
	}
}

func TestAStreamWithoutAFinishReasonIsHeardToItsLastCharacter(t *testing.T) {
	t.Parallel()

	var heard heardStream
	resp, err := answerTo(t, `data: {"choices":[{"index":0,"delta":{"content":"one <"}}]}`+"\n\ndata: [DONE]\n\n",
		llms.WithStreamingFunc(heard.hear))

	require.NoError(t, err)
	assert.Equal(t, "one <", resp.Choices[0].Content)
	assert.Equal(t, "one <", heard.text)

	heard = heardStream{}
	resp, err = answerTo(t, `data: {"choices":[{"index":0,"delta":{"content":"<think>two <"}}]}`+"\n\ndata: [DONE]\n\n",
		llms.WithStreamingFunc(heard.hear))

	require.NoError(t, err)
	assert.Equal(t, "two <", resp.Choices[0].Reasoning.Content)
	assert.Equal(t, "two <", heard.thought)
}

func TestAListenerThatRefusesPartOfAWholeAnswerEndsTheCall(t *testing.T) {
	t.Parallel()

	for _, refused := range []streaming.ChunkType{streaming.ChunkTypeText, streaming.ChunkTypeToolCall} {
		stopped := errors.New("the listener left")
		_, err := answerTo(t, `{"id":"1","choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant",`+
			`"content":"looking","tool_calls":[{"id":"c1","type":"function","function":{"name":"lookup","arguments":"{}"}}]}}]}`,
			llms.WithStreamingFunc(func(_ context.Context, chunk streaming.Chunk) error {
				if chunk.Type == refused {
					return stopped
				}
				return nil
			}))
		require.ErrorIs(t, err, stopped, refused)
	}
}

func TestACallUnderFinishReasonStopIsNoFinalJSON(t *testing.T) {
	t.Parallel()

	resp, err := answerTo(t, `{"choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"",`+
		`"tool_calls":[{"id":"c1","type":"function","function":{"name":"lookup","arguments":"{}"}}]}}]}`,
		llms.WithStructuredOutput(llms.StructuredOutputConfig{
			Name:   "answer",
			Schema: []byte(`{"type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false}`),
		}))

	require.NoError(t, err)
	assert.Len(t, resp.Choices[0].ToolCalls, 1)
}

func TestAnOlderFunctionCallIsJoinedFromItsChunks(t *testing.T) {
	t.Parallel()

	resp, err := answerTo(t, `data:{"choices":[{"index":0,"delta":{"function_call":{"name":"lookup","arguments":"{\"city\":"}}}]}`+"\n\n"+
		`data:{"choices":[{"index":0,"delta":{"function_call":{"arguments":"\"Paris\"}"}},"finish_reason":"function_call"}]}`+"\n\n",
		llms.WithStreamingFunc(new(heardStream).hear))

	require.NoError(t, err)
	assert.Equal(t, &llms.FunctionCall{Name: "lookup", Arguments: `{"city":"Paris"}`}, resp.Choices[0].FuncCall)
}

func TestAFinishReasonOfNullEndsNothing(t *testing.T) {
	t.Parallel()

	resp, err := answerTo(t, `data: {"choices":[{"index":0,"delta":{"content":"sixty"},"finish_reason":"null"}]}`+"\n\n",
		llms.WithStreamingFunc(new(heardStream).hear))

	require.ErrorIs(t, err, llms.ErrIncompleteStream)
	assert.Equal(t, "sixty", resp.Choices[0].Content)
}

func TestACallKeepsItsNameAndArgumentsBesideAMistypedID(t *testing.T) {
	t.Parallel()

	resp, err := answerTo(t, `{"choices":[{"message":{"role":"assistant","content":"","tool_calls":[`+
		`{"id":123,"type":"function","function":{"name":"lookup","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}`)

	require.NoError(t, err)
	require.Len(t, resp.Choices[0].ToolCalls, 1)
	assert.Equal(t, "lookup", resp.Choices[0].ToolCalls[0].FunctionCall.Name)
	assert.NotEmpty(t, resp.Choices[0].ToolCalls[0].ID)
}

func TestAnAnswerThatCannotBeReadEndsTheListenersStream(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"gpt-4.1", "gpt-6-luna"} {
		var ends int
		llm := newUnitLLM(t, WithModel(model), WithHTTPClient(&responsesDoer{answer: `{"id":`}))
		_, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, lookupTool,
			llms.WithStreamingFunc(func(_ context.Context, chunk streaming.Chunk) error {
				if chunk.Type == streaming.ChunkTypeDone {
					ends++
				}
				return nil
			}))

		require.Error(t, err, model)
		assert.Equal(t, 1, ends, model)
	}
}
