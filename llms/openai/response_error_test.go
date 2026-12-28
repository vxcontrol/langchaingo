package openai

import (
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
)

func answerWith(t *testing.T, body string) (*llms.ContentResponse, error) {
	t.Helper()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(srv.Close)

	llm, err := New(WithBaseURL(srv.URL), WithToken("token"), WithModel("openai/gpt-4.1"))
	require.NoError(t, err)

	return llm.GenerateContent(t.Context(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")})
}

func TestAResponseFinishedWithAnErrorIsAProviderFailure(t *testing.T) {
	t.Parallel()

	resp, err := answerWith(t, `{"id":"gen-1","object":"chat.completion","created":1,"model":"openai/gpt-4.1",`+
		`"choices":[{"index":0,"message":{"role":"assistant","content":"partial output"},"finish_reason":"error",`+
		`"error":{"code":502,"message":"Provider disconnected mid-stream"}}]}`)

	require.ErrorIs(t, err, llms.ErrStreamFailed)
	assert.Contains(t, err.Error(), "Provider disconnected mid-stream")
	require.NotNil(t, resp)
	assert.Equal(t, "partial output", resp.Choices[0].Content)
}

func TestAnErrorOfAChoiceIsAProviderFailureWhateverItsFinishReason(t *testing.T) {
	t.Parallel()

	for _, reason := range []string{`null`, `"stop"`} {
		resp, err := answerWith(t, `{"choices":[{"index":0,"message":{"role":"assistant","content":"partial output"},`+
			`"finish_reason":`+reason+`,"error":{"code":502,"message":"Provider disconnected mid-stream"}}]}`)

		require.ErrorIs(t, err, llms.ErrStreamFailed, reason)
		require.NotNil(t, resp)
		assert.Equal(t, "partial output", resp.Choices[0].Content)
	}
}

func TestAFailureThatIsTheWholeObjectIsAProviderFailure(t *testing.T) {
	t.Parallel()

	const failure = `{"object":"error","message":"list index out of range","type":"BadRequestError","param":null,"code":400}`
	for manner, body := range map[string]string{
		"whole":    failure,
		"streamed": `data: {"choices":[{"index":0,"delta":{"content":"port 22 and"}}]}` + "\n\ndata: " + failure + "\n\ndata: [DONE]\n\n",
	} {
		resp, err := answerTo(t, body, llms.WithStreamingFunc(new(heardStream).hear))

		var got *llms.StreamError
		require.ErrorAs(t, err, &got, manner)
		assert.Equal(t, llms.StreamError{Message: "list index out of range", Type: "BadRequestError", Code: "400"}, *got)
		if manner == "streamed" {
			require.NotNil(t, resp)
			assert.Equal(t, "port 22 and", resp.Choices[0].Content)
		}
	}
}

func TestTheWordsOfTheProviderBehindOpenRouterAreKeptInEitherForm(t *testing.T) {
	t.Parallel()

	const said = `{"error":{"message":"This model's maximum context length is 131072 tokens"}}`
	for form, raw := range map[string]string{"as a text": strconv.Quote(said), "as an object": said} {
		_, err := answerTo(t, `{"error":{"message":"Provider returned error","code":400,"metadata":{"raw":`+raw+`}}}`)

		var overflow *llms.ErrContextOverflow
		require.ErrorAs(t, err, &overflow, form)
		assert.ErrorContains(t, err, "maximum context length is 131072 tokens", form)
	}

	_, err := answerTo(t, `{"error":{"message":"Provider returned error","code":502,"metadata":{"raw":null}}}`)
	require.ErrorContains(t, err, "Provider returned error")
	assert.NotContains(t, err.Error(), "null")
}

func TestAnOverflowReportedInsideAStreamHasTheTypeOfARefusedOne(t *testing.T) {
	t.Parallel()

	_, err := answerTo(t, `data: {"error":{"message":"Your input exceeds the context window","code":"context_length_exceeded"}}`+"\n\n",
		llms.WithStreamingFunc(new(heardStream).hear))

	var overflow *llms.ErrContextOverflow
	require.ErrorAs(t, err, &overflow)
	require.ErrorIs(t, err, llms.ErrStreamFailed)
}

func TestAnErrorBodyServedWithStatus200IsAProviderFailure(t *testing.T) {
	t.Parallel()

	_, err := answerWith(t, `{"error":{"code":502,"message":"Provider returned error"}}`)

	require.ErrorIs(t, err, llms.ErrStreamFailed)
	assert.Contains(t, err.Error(), "Provider returned error")
}

func TestAResponseInterruptedByTheProviderIsAProviderFailure(t *testing.T) {
	t.Parallel()

	for _, reason := range []string{"insufficient_system_resource", "aborted", "abort", "network_error"} {
		t.Run(reason, func(t *testing.T) {
			t.Parallel()

			resp, err := answerWith(t, `{"id":"1","object":"chat.completion","created":1,"model":"m",`+
				`"choices":[{"index":0,"message":{"role":"assistant","content":"partial output"},`+
				`"finish_reason":"`+reason+`"}]}`)

			require.ErrorIs(t, err, llms.ErrStreamFailed)
			require.NotNil(t, resp)
			assert.Equal(t, "partial output", resp.Choices[0].Content)
		})
	}
}

func TestARefusalKeepsTheNamesTheVendorGaveIt(t *testing.T) {
	t.Parallel()

	for name, tc := range map[string]struct {
		body string
		want llms.APIError
	}{
		"Mistral": {
			`{"object":"error","message":"Rate limit exceeded","type":"rate_limited","param":null,"code":"1300","raw_status_code":429}`,
			llms.APIError{Message: "Rate limit exceeded", Type: "rate_limited", Code: "1300"},
		},
		"vLLM": {
			`{"object":"error","message":"Too many tokens","type":"BadRequestError","param":null,"code":400}`,
			llms.APIError{Message: "Too many tokens", Type: "BadRequestError", Code: "400"},
		},
		"xAI": {
			`{"code":"invalid-argument","error":"top_p must be positive"}`,
			llms.APIError{Message: "top_p must be positive", Code: "invalid-argument"},
		},
		"nested names without a message": {
			`{"error":{"type":"rate_limit_error","code":"slow_down"}}`,
			llms.APIError{Message: `{"type":"rate_limit_error","code":"slow_down"}`, Type: "rate_limit_error", Code: "slow_down"},
		},
		"the provider behind OpenRouter": {
			`{"error":{"message":"Provider returned error","code":400,"metadata":{"raw":"{\"error\":{\"message\":\"This model's maximum ` +
				`context length is 131072 tokens.\",\"code\":\"context_length_exceeded\"}}","provider_name":"OpenAI"}}}`,
			llms.APIError{Message: "Provider returned error: This model's maximum context length is 131072 tokens.", Code: "400"},
		},
		"a provider behind OpenRouter that answers in words": {
			`{"error":{"message":"Provider returned error","code":429,"metadata":{"raw":"rate limited upstream","provider_name":"Novita"}}}`,
			llms.APIError{Message: "Provider returned error: rate limited upstream", Code: "429"},
		},
		"a message beside nested names": {
			`{"error":{"code":"rate_limit"},"message":"Too many requests, retry in 20s"}`,
			llms.APIError{Message: "Too many requests, retry in 20s", Code: "rate_limit"},
		},
		"a message of another shape": {
			`{"message":{"detail":[]},"type":"invalid_request_error","code":null}`,
			llms.APIError{Message: `{"message":{"detail":[]},"type":"invalid_request_error","code":null}`, Type: "invalid_request_error"},
		},
		"a long number for a code": {
			`{"error":{"message":"busy","code":1000013}}`,
			llms.APIError{Message: "busy", Code: "1000013"},
		},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.WriteHeader(http.StatusTooManyRequests)
				_, _ = io.WriteString(w, tc.body)
			}))
			t.Cleanup(srv.Close)
			llm := newUnitLLM(t, WithBaseURL(srv.URL), WithModel("my-model"))
			_, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")})

			var refusal *llms.APIError
			require.ErrorAs(t, err, &refusal)
			tc.want.StatusCode = http.StatusTooManyRequests
			assert.Equal(t, tc.want, *refusal)
		})
	}
}

func TestAnErrorFieldThatSaysNothingLeavesTheAnswer(t *testing.T) {
	t.Parallel()

	const responses = `{"id":"resp_1","status":"completed","error":%s,"output":[{"type":"message","id":"msg_1",` +
		`"content":[{"type":"output_text","text":"sixty rooms"}]}]}`
	for manner, tc := range map[string]struct {
		model, body string
		streams     bool
	}{
		"whole": {
			model: "gpt-4.1",
			body:  `{"error":%s,"choices":[{"index":0,"message":{"role":"assistant","content":"sixty rooms"},"finish_reason":"stop"}]}`,
		},
		"streamed": {
			model: "gpt-4.1", streams: true,
			body: `data: {"error":%[1]s,"choices":[{"index":0,"error":%[1]s,"delta":{"content":"sixty rooms"},"finish_reason":"stop"}]}` + "\n\n",
		},
		"whole on Responses":    {model: "gpt-6-luna", body: responses},
		"streamed on Responses": {model: "gpt-6-luna", body: `data: {"type":"response.completed","response":` + responses + "}\n\n", streams: true},
	} {
		for _, empty := range []string{`""`, `{}`, `false`, `{"code":0,"message":""}`} {
			t.Run(manner+" "+empty, func(t *testing.T) {
				t.Parallel()

				opts := []llms.CallOption{lookupTool}
				if tc.streams {
					opts = append(opts, llms.WithStreamingFunc(new(heardStream).hear))
				}
				doer := &responsesDoer{answer: fmt.Sprintf(tc.body, empty)}
				resp, err := newUnitLLM(t, WithModel(tc.model), WithHTTPClient(doer)).
					GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, opts...)

				require.NoError(t, err)
				assert.Equal(t, "sixty rooms", resp.Choices[0].Content)
				assert.Equal(t, "stop", resp.Choices[0].StopReason)
			})
		}
	}
}

func TestAnErrorFieldOfAnotherShapeIsStillAnError(t *testing.T) {
	t.Parallel()

	for _, shape := range []string{`true`, `["boom"]`, `{"detail":"boom"}`, `{"message":{"detail":"boom"}}`} {
		for _, body := range []string{
			`{"error":` + shape + `}`,
			`data: {"choices":[{"index":0,"delta":{"content":"sixty "}}]}` + "\n\n" + `data: {"error":` + shape + "}\n\ndata: [DONE]\n\n",
		} {
			_, err := answerTo(t, body, llms.WithStreamingFunc(new(heardStream).hear))
			var failure *llms.StreamError
			require.ErrorAs(t, err, &failure, body)
			assert.Equal(t, shape, failure.Message)
		}
	}
}

func TestAMiniMaxStatusOtherThanZeroIsAProviderFailure(t *testing.T) {
	t.Parallel()

	const (
		limited   = `"base_resp":{"status_code":1002,"status_msg":"rate limit"}`
		sensitive = `"base_resp":{"status_code":1027,"status_msg":"output new_sensitive"}`
		partial   = `data: {"choices":[{"index":0,"delta":{"content":"sixty"}}]}` + "\n\n"
	)
	for name, tc := range map[string]struct {
		body, code, message, content string
		streams                      bool
	}{
		"instead of an answer": {body: `{"choices":null,` + limited + `}`, code: "1002", message: "rate limit"},
		"beside a cut answer": {
			body: `{"choices":[{"index":0,"message":{"role":"assistant","content":"sixty"},"finish_reason":"stop"}],` + sensitive + `}`,
			code: "1027", message: "output new_sensitive", content: "sixty",
		},
		"whole to a streaming call": {body: `{"choices":null,` + limited + `}`, code: "1002", message: "rate limit", streams: true},
		"instead of a stream":       {body: `data: {"choices":null,` + limited + "}\n\n", code: "1002", message: "rate limit", streams: true},
		"inside a stream": {
			body: partial + `data: {"choices":null,` + sensitive + "}\n\ndata: [DONE]\n\n",
			code: "1027", message: "output new_sensitive", content: "sixty", streams: true,
		},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			var opts []llms.CallOption
			if tc.streams {
				opts = append(opts, llms.WithStreamingFunc(new(heardStream).hear))
			}
			resp, err := answerTo(t, tc.body, opts...)

			var failure *llms.StreamError
			require.ErrorAs(t, err, &failure)
			assert.Equal(t, llms.StreamError{Message: tc.message, Code: tc.code}, *failure)
			if tc.content == "" {
				assert.Nil(t, resp)
				return
			}
			assert.Equal(t, tc.content, resp.Choices[0].Content)
		})
	}

	resp, err := answerTo(t, `{"choices":[{"index":0,"message":{"role":"assistant","content":"sixty rooms"},"finish_reason":"stop"}],"base_resp":"ok"}`)
	require.NoError(t, err)
	assert.Equal(t, "sixty rooms", resp.Choices[0].Content)
}
