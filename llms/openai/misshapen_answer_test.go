package openai

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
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

	for name, chunk := range map[string]string{
		"created": `{"created":"123","choices":[{"index":0,"delta":{"content":"sixty rooms"}}]}`,
		"index":   `{"choices":[{"index":"0","delta":{"content":"sixty rooms"}}]}`,
		"usage":   `{"usage":{"prompt_tokens":"7"},"choices":[{"index":0,"delta":{"content":"sixty rooms"}}]}`,
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			var heard heardStream
			resp, err := answerTo(t, "data: "+chunk+"\n\n"+
				`data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`+"\n\ndata: [DONE]\n\n",
				llms.WithStreamingFunc(heard.hear))

			require.NoError(t, err)
			assert.Equal(t, "sixty rooms", resp.Choices[0].Content)
			assert.Equal(t, "sixty rooms", heard.text)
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
