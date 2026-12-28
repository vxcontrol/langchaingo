package llms_test

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/anthropic"
	"github.com/vxcontrol/langchaingo/llms/googleai"
	"github.com/vxcontrol/langchaingo/llms/openai"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

type errorDoor struct {
	open     func(t *testing.T, url string) llms.Model
	mapError func(error) error
}

var errorDoors = map[string]errorDoor{
	"openai": {func(t *testing.T, url string) llms.Model {
		t.Helper()
		llm, err := openai.New(openai.WithToken("key"), openai.WithBaseURL(url), openai.WithModel("gpt-5.4-mini"))
		require.NoError(t, err)
		return llm
	}, openai.MapError},
	"anthropic": {func(t *testing.T, url string) llms.Model {
		t.Helper()
		llm, err := anthropic.New(anthropic.WithToken("key"), anthropic.WithBaseURL(url), anthropic.WithModel("claude-haiku-5-5"))
		require.NoError(t, err)
		return llm
	}, anthropic.MapError},
	"googleai": {func(t *testing.T, url string) llms.Model {
		t.Helper()
		llm, err := googleai.New(t.Context(), googleai.WithAPIKey("key"), googleai.WithEndpoint(url), googleai.WithDefaultModel("gemini-3.8-flash"))
		require.NoError(t, err)
		return llm
	}, googleai.MapError},
}

func silentStream() llms.CallOption {
	return llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil })
}

func TestTheCodeOfARefusalIsReadFromTheVendorsAnswer(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		door, name string
		status     int
		body       string
		want       llms.ErrorCode
		words      string
	}{
		{"openai", "an overflow whose count holds 429", 400,
			`{"error":{"message":"This model's maximum context length is 128000 tokens. However, your messages resulted in 142900 tokens.","type":"invalid_request_error","code":"context_length_exceeded"}}`,
			llms.ErrCodeTokenLimit, "142900"},
		{"openai", "an empty balance", 429,
			`{"error":{"message":"You have no credits left.","type":"insufficient_quota","code":"credit_balance_exhausted"}}`,
			llms.ErrCodeQuotaExceeded, "no credits left"},
		{"openai", "a spend limit", 429,
			`{"error":{"message":"The project is over its limit.","type":"insufficient_quota","code":"project_spend_limit_exceeded"}}`,
			llms.ErrCodeQuotaExceeded, "over its limit"},
		{"openai", "a wrong key", 401,
			`{"error":{"message":"Incorrect API key provided.","type":"invalid_request_error","code":"invalid_api_key"}}`,
			llms.ErrCodeAuthentication, "Incorrect API key"},
		{"openai", "an unknown model", 404,
			`{"error":{"message":"The model does not exist.","type":"invalid_request_error","code":"model_not_found"}}`,
			llms.ErrCodeResourceNotFound, "does not exist"},
		{"openai", "a busy model", 503,
			`{"error":{"message":"The model is overloaded.","type":"service_unavailable_error","code":"server_is_overloaded"}}`,
			llms.ErrCodeProviderUnavailable, "overloaded"},
		{"openai", "a field it does not take", 400,
			`{"error":{"message":"Unknown parameter: 'n4290'.","type":"invalid_request_error","code":"unknown_parameter"}}`,
			llms.ErrCodeInvalidRequest, "n4290"},
		{"anthropic", "an overflow whose count holds 429", 400,
			`{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 214290 tokens > 200000 maximum"}}`,
			llms.ErrCodeTokenLimit, "214290"},
		{"anthropic", "billing", 402,
			`{"type":"error","error":{"type":"billing_error","message":"Check your payment details."}}`,
			llms.ErrCodeQuotaExceeded, "payment details"},
		{"anthropic", "an empty balance under a 400", 400,
			`{"type":"error","error":{"type":"invalid_request_error","message":"Your credit balance is too low to access the Anthropic API."}}`,
			llms.ErrCodeQuotaExceeded, "balance is too low"},
		{"openai", "an output limit the thinking alone reached", 400,
			`{"error":{"message":"Could not finish the message because max_tokens or model output limit was reached.","type":"invalid_request_error"}}`,
			llms.ErrCodeTruncated, "output limit was reached"},
		{"anthropic", "the monthly spend cap", 429,
			`{"type":"error","error":{"type":"rate_limit_error","message":"You have reached your API usage limits","details":{"error_code":"enforced_spend_limit_reached"}}}`,
			llms.ErrCodeQuotaExceeded, "usage limits"},
		{"anthropic", "an overloaded API", 529,
			`{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`,
			llms.ErrCodeProviderUnavailable, "Overloaded"},
		{"anthropic", "a timeout under a 500", 500,
			`{"type":"error","error":{"type":"timeout_error","message":"The request timed out"}}`,
			llms.ErrCodeTimeout, "timed out"},
		{"googleai", "an overflow whose count holds 429", 400,
			`{"error":{"code":400,"status":"INVALID_ARGUMENT","message":"The input token count (1142900) exceeds the maximum number of tokens allowed (1048576)."}}`,
			llms.ErrCodeTokenLimit, "1142900"},
		{"googleai", "a wrong key", 400,
			`{"error":{"code":400,"status":"INVALID_ARGUMENT","message":"API key not valid. Please pass a valid API key.","details":[{"@type":"type.googleapis.com/google.rpc.ErrorInfo","reason":"API_KEY_INVALID"}]}}`,
			llms.ErrCodeAuthentication, "API key not valid"},
		{"googleai", "an unknown model", 404,
			`{"error":{"code":404,"status":"NOT_FOUND","message":"models/gemini-9 is not found"}}`,
			llms.ErrCodeResourceNotFound, "gemini-9"},
		{"googleai", "a busy model", 503,
			`{"error":{"code":503,"status":"UNAVAILABLE","message":"The model is overloaded."}}`,
			llms.ErrCodeProviderUnavailable, "overloaded"},
	} {
		t.Run(tc.door+": "+tc.name, func(t *testing.T) {
			t.Parallel()

			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(tc.status)
				fmt.Fprint(w, tc.body)
			}))
			defer server.Close()

			door := errorDoors[tc.door]
			_, err := llms.GenerateFromSinglePrompt(t.Context(), door.open(t, server.URL), "hello")
			require.Error(t, err)
			assert.Equal(t, tc.want, llms.ErrorCodeOf(err))

			mapped := door.mapError(err)
			require.ErrorIs(t, mapped, &llms.Error{Code: tc.want})
			assert.ErrorContains(t, mapped, tc.words)
			assert.Equal(t, mapped, door.mapError(mapped), "a mapped error stays as it is")
		})
	}
}

func codeOfAnswer(t *testing.T, door string, status int, answer string, opts ...llms.CallOption) llms.ErrorCode {
	t.Helper()

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		fmt.Fprint(w, answer)
	}))
	defer server.Close()
	_, err := llms.GenerateFromSinglePrompt(t.Context(), errorDoors[door].open(t, server.URL), "hello", opts...)
	require.Error(t, err)
	return llms.ErrorCodeOf(err)
}

func TestARefusalThatAGatewayPassesOnInWordsAloneKeepsItsCode(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		door, answer string
		want         llms.ErrorCode
	}{
		{"openai", `{"error":{"message":"Incorrect API key provided."}}`, llms.ErrCodeAuthentication},
		{"openai", `{"error":{"message":"Invalid API key"}}`, llms.ErrCodeAuthentication},
		{"openai", `{"error":{"message":"API key not found","type":"invalid_request_error"}}`, llms.ErrCodeAuthentication},
		{"openai", `{"error":{"message":"Billing hard limit reached"}}`, llms.ErrCodeQuotaExceeded},
		{"googleai", `{"error":{"code":400,"status":"INVALID_ARGUMENT","message":"API key not valid. Please pass a valid API key."}}`, llms.ErrCodeAuthentication},
	} {
		assert.Equal(t, tc.want, codeOfAnswer(t, tc.door, http.StatusBadRequest, tc.answer), tc.answer)
		if tc.door == "openai" {
			assert.Equal(t, tc.want, codeOfAnswer(t, tc.door, http.StatusOK, "data: "+tc.answer+"\n\n", silentStream()), "in a stream: %s", tc.answer)
		}
	}
}

func TestALimitPerMinuteIsNoEmptyBalance(t *testing.T) {
	t.Parallel()

	const (
		said = `You exceeded your current quota, please check your plan and billing details.\n* Quota exceeded for metric: ` +
			`generativelanguage.googleapis.com/generate_content_paid_tier_input_token_count, limit: 1000000\nPlease retry in 36.87s.`
		google  = `{"error":{"code":429,"message":"` + said + `","status":"RESOURCE_EXHAUSTED"}}`
		litellm = `{"error":{"message":"litellm.RateLimitError: ` + said + `","type":null,"param":null,"code":"429"}}`
	)
	for _, tc := range []struct {
		door   string
		status int
		answer string
		want   llms.ErrorCode
	}{
		{"googleai", http.StatusTooManyRequests, google, llms.ErrCodeRateLimit},
		{"openai", http.StatusTooManyRequests, google, llms.ErrCodeRateLimit},
		{"openai", http.StatusTooManyRequests, litellm, llms.ErrCodeRateLimit},
		{"openai", http.StatusBadGateway, `{"error":{"message":"` + said + `"}}`, llms.ErrCodeProviderUnavailable},
		{"openai", http.StatusBadRequest, `{"error":{"message":"` + said + `"}}`, llms.ErrCodeInvalidRequest},
	} {
		assert.Equal(t, tc.want, codeOfAnswer(t, tc.door, tc.status, tc.answer), "%s, %d", tc.door, tc.status)
		assert.Equal(t, tc.want, codeOfAnswer(t, tc.door, tc.status, tc.answer, silentStream()), "%s, %d, streamed", tc.door, tc.status)
	}
	for _, tc := range []struct {
		door, answer string
		want         llms.ErrorCode
	}{
		{"googleai", google + "\n\n", llms.ErrCodeRateLimit},
		{"openai", "data: " + litellm + "\n\n", llms.ErrCodeRateLimit},
		{"openai", `data: {"error":{"message":"` + said + `","type":"server_error"}}` + "\n\n", llms.ErrCodeProviderUnavailable},
		{"anthropic", "event: error\n" + `data: {"type":"error","error":{"type":"api_error","message":"` + said + `"}}` + "\n\n", llms.ErrCodeProviderUnavailable},
	} {
		assert.Equal(t, tc.want, codeOfAnswer(t, tc.door, http.StatusOK, tc.answer, silentStream()), "%s in the stream: %.60s", tc.door, tc.answer)
	}
}

func TestEveryDoorTellsThePauseTheVendorAsksFor(t *testing.T) {
	t.Parallel()

	for name, body := range map[string]string{
		"openai":    `{"error":{"message":"Slow down.","type":"rate_limit_error","code":"slow_down"}}`,
		"anthropic": `{"type":"error","error":{"type":"rate_limit_error","message":"Too many tokens a minute"}}`,
		"googleai": `{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","message":"You exceeded your current quota",` +
			`"details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure"},{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"17s"}]}}`,
	} {
		for _, streamed := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s, streamed %v", name, streamed), func(t *testing.T) {
				t.Parallel()

				server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					w.Header().Set("Content-Type", "application/json")
					if name != "googleai" {
						w.Header().Set("Retry-After", "17")
					}
					w.WriteHeader(http.StatusTooManyRequests)
					fmt.Fprint(w, body)
				}))
				defer server.Close()

				var opts []llms.CallOption
				if streamed {
					opts = append(opts, silentStream())
				}
				_, err := llms.GenerateFromSinglePrompt(t.Context(), errorDoors[name].open(t, server.URL), "hello", opts...)
				assert.True(t, llms.IsRateLimitError(err), "%v", err)
				var answer *llms.APIError
				require.ErrorAs(t, err, &answer)
				assert.Equal(t, 17*time.Second, answer.RetryAfter)
				assert.Equal(t, http.StatusTooManyRequests, answer.StatusCode)
			})
		}
	}
}

func TestTheCallersOwnEndAndAnUnreachableServerAreToldFromARefusal(t *testing.T) {
	t.Parallel()

	for name, door := range errorDoors {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			release := make(chan struct{})
			server := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
				select {
				case <-r.Context().Done():
				case <-release:
				}
			}))
			defer server.Close()
			defer close(release)
			llm := door.open(t, server.URL)

			ctx, cancel := context.WithCancel(t.Context())
			time.AfterFunc(50*time.Millisecond, cancel)
			_, err := llms.GenerateFromSinglePrompt(ctx, llm, "hello")
			assert.True(t, llms.IsCanceledError(err), "%v", err)

			ctx, cancel = context.WithTimeout(t.Context(), 50*time.Millisecond)
			defer cancel()
			_, err = llms.GenerateFromSinglePrompt(ctx, llm, "hello")
			assert.True(t, llms.IsTimeoutError(err), "%v", err)

			gone := httptest.NewServer(http.NotFoundHandler())
			gone.Close()
			_, err = llms.GenerateFromSinglePrompt(t.Context(), door.open(t, gone.URL), "hello")
			assert.True(t, llms.IsProviderUnavailableError(err), "%v", err)
		})
	}
}

func TestAFailedCallKeepsTheSecretsOfItsAddress(t *testing.T) {
	t.Parallel()

	gone := httptest.NewServer(http.NotFoundHandler())
	gone.Close()
	withSecrets := strings.Replace(gone.URL, "http://", "http://user:pass-secret@", 1) + "/v1?token=query-secret"
	for name, door := range errorDoors {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			_, err := llms.GenerateFromSinglePrompt(t.Context(), door.open(t, withSecrets), "hello")
			require.Error(t, err)
			assert.NotContains(t, err.Error(), "secret")

			_, err = llms.GenerateFromSinglePrompt(t.Context(), door.open(t, "http://user:s3cret%Pass@host"), "hello")
			require.Error(t, err)
			assert.NotContains(t, err.Error(), "s3cret")
		})
	}
}

func TestTheCodeOfAnErrorInsideAStream(t *testing.T) {
	t.Parallel()

	for want, stream := range map[llms.ErrorCode]*llms.StreamError{
		llms.ErrCodeProviderUnavailable: {Message: "Overloaded", Type: "overloaded_error"},
		llms.ErrCodeRateLimit:           {Message: "Slow down", Code: "429"},
		llms.ErrCodeQuotaExceeded:       {Message: "No credits", Type: "insufficient_quota", Code: "credit_balance_exhausted"},
		llms.ErrCodeInvalidRequest:      {Message: "Bad field", Type: "invalid_request_error"},
		llms.ErrCodeAuthentication:      {Message: "Wrong key", Type: "api_error", Code: "401"},
		llms.ErrCodeTokenLimit:          {Message: "Too long", Type: "server_error", Code: "413"},
		llms.ErrCodeUnknown:             {Message: "Something else", Type: "novel_error"},
	} {
		assert.Equal(t, want, llms.ErrorCodeOf(fmt.Errorf("call: %w", stream)), "%v", stream)
	}
	assert.Equal(t, llms.ErrCodeQuotaExceeded, llms.ErrorCodeOf(&llms.StreamError{Message: "Your credit balance is too low", Type: "invalid_request_error"}))
	assert.Equal(t, llms.ErrCodeProviderUnavailable, llms.ErrorCodeOf(&llms.StreamError{Message: "Try again", Type: "server_error"}))
	assert.Equal(t, llms.ErrCodeProviderUnavailable, llms.ErrorCodeOf(&llms.StreamError{Message: "Try again", Code: "server_error"}))
	assert.Equal(t, llms.ErrCodeAuthentication, llms.ErrorCodeOf(&llms.APIError{StatusCode: http.StatusUnauthorized, Type: "api_error"}))
	assert.Equal(t, llms.ErrCodeProviderUnavailable, llms.ErrorCodeOf(&llms.APIError{StatusCode: http.StatusInternalServerError, Type: "server_error"}))
	assert.Equal(t, llms.ErrCodeTimeout, llms.ErrorCodeOf(&net.DNSError{Err: "i/o timeout", IsTimeout: true}))
	assert.Equal(t, llms.ErrCodeUnknown, llms.ErrorCodeOf(errors.New("status 429")), "digits of a text are no status")
	assert.Equal(t, llms.ErrCodeUnknown, llms.ErrorCodeOf(nil))
}

func TestAnAnswerWithoutABodyNamesTheAddressCalled(t *testing.T) {
	t.Parallel()

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusNotFound) }))
	defer server.Close()
	for name, path := range map[string]string{"openai": "/chat/completions", "anthropic": "/messages"} {
		_, err := llms.GenerateFromSinglePrompt(t.Context(), errorDoors[name].open(t, server.URL), "hello")
		require.ErrorContains(t, err, "404: POST "+server.URL+path)
	}
}

func TestBrokenArgumentsInTheHistoryAreNoLostConnection(t *testing.T) {
	t.Parallel()

	for _, name := range []string{"anthropic", "googleai"} {
		_, err := errorDoors[name].open(t, "http://127.0.0.1:1").GenerateContent(t.Context(), []llms.MessageContent{
			llms.TextParts(llms.ChatMessageTypeHuman, "list it"),
			{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{llms.ToolCall{
				ID: "call_cut", Type: "function", FunctionCall: &llms.FunctionCall{Name: "terminal", Arguments: `{"input":"ls -la /et`},
			}}},
			{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{llms.ToolCallResponse{ToolCallID: "call_cut", Name: "terminal", Content: "x"}}},
		})
		require.ErrorContains(t, err, "not a JSON object", name)
		require.NotErrorIs(t, err, io.ErrUnexpectedEOF, name)
		assert.ErrorContains(t, err, "call_cut", name)
	}
}

func TestTheNumbersOfAStreamAreAVendorsOrAStatus(t *testing.T) {
	t.Parallel()

	for code, want := range map[string]llms.ErrorCode{
		"1002": llms.ErrCodeRateLimit, "1039": llms.ErrCodeRateLimit, "1004": llms.ErrCodeAuthentication, "1008": llms.ErrCodeQuotaExceeded,
		"1027": llms.ErrCodeContentFilter, "2013": llms.ErrCodeInvalidRequest, "2022": llms.ErrCodeResourceNotFound,
		"2049": llms.ErrCodeAuthentication, "2056": llms.ErrCodeQuotaExceeded, "2062": llms.ErrCodeRateLimit,
		"2064": llms.ErrCodeProviderUnavailable, "2066": llms.ErrCodeTimeout, "2069": llms.ErrCodeResourceNotFound,
		"1000": llms.ErrCodeProviderUnavailable, "1033": llms.ErrCodeProviderUnavailable, "1046": llms.ErrCodeContentFilter,
		"1200": llms.ErrCodeProviderUnavailable, "1230": llms.ErrCodeProviderUnavailable, "1234": llms.ErrCodeProviderUnavailable, "1302": llms.ErrCodeRateLimit, "1305": llms.ErrCodeProviderUnavailable,
		"503": llms.ErrCodeProviderUnavailable, "4711": llms.ErrCodeUnknown,
	} {
		assert.Equal(t, want, llms.ErrorCodeOf(&llms.StreamError{Code: code}), code)
	}
}
