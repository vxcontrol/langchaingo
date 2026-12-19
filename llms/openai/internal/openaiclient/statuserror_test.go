package openaiclient

import (
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/vxcontrol/langchaingo/llms"
)

func answer(status int, body io.Reader) *http.Response {
	return &http.Response{StatusCode: status, Header: http.Header{}, Body: io.NopCloser(body)}
}

func TestStatusErrorKeepsTheNamesAndThePauseOfTheProvider(t *testing.T) {
	for name, tc := range map[string]struct {
		header, body string
		want         llms.APIError
	}{
		"OpenAI out of credits": {
			body: `{"error":{"message":"No credits.","type":"insufficient_quota","code":"credit_balance_exhausted"}}`,
			want: llms.APIError{StatusCode: 429, Message: "No credits.", Type: "insufficient_quota", Code: "credit_balance_exhausted"},
		},
		"a pause in seconds": {
			header: "7", body: `{"error":{"message":"Slow down.","type":"rate_limit_error","code":"slow_down"}}`,
			want: llms.APIError{StatusCode: 429, Message: "Slow down.", Type: "rate_limit_error", Code: "slow_down", RetryAfter: 7 * time.Second},
		},
		"a numeric code": {
			body: `{"error":{"message":"busy","code":1302}}`,
			want: llms.APIError{StatusCode: 429, Message: "busy", Code: "1302"},
		},
		"a page of a proxy": {
			header: "soon", body: `<html>busy</html>`,
			want: llms.APIError{StatusCode: 429, Message: "<html>busy</html>"},
		},
	} {
		t.Run(name, func(t *testing.T) {
			response := answer(429, strings.NewReader(tc.body))
			if tc.header != "" {
				response.Header.Set("Retry-After", tc.header)
			}
			var got *llms.APIError
			if err := statusError(response); !errors.As(err, &got) || *got != tc.want {
				t.Errorf("got %+v, want %+v", got, tc.want)
			}
		})
	}
}

func TestStatusErrorSurfacesProviderText(t *testing.T) {
	cases := []struct {
		name, body, want string
	}{
		{"openai shape", `{"error":{"message":"bad request","type":"invalid"}}`, "bad request"},
		{"xai shape", `{"code":"invalid-argument","error":"Model grok-4.5 does not support parameter presencePenalty."}`, "presencePenalty"},
		{"plain text", "upstream exploded", "upstream exploded"},
		{"empty body", "", "400"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := statusError(answer(400, strings.NewReader(tc.body)))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("got %v, want it to contain %q", err, tc.want)
			}
		})
	}
}

func TestStatusErrorCapsTheQuotedBody(t *testing.T) {
	err := statusError(answer(500, strings.NewReader(strings.Repeat("x", maxErrorBodyBytes*4))))
	if len(err.Error()) > maxErrorBodyBytes+128 {
		t.Fatalf("error grew to %d bytes, want it capped near %d", len(err.Error()), maxErrorBodyBytes)
	}
}

func TestStatusErrorParsesABodyLargerThanTwoKilobytes(t *testing.T) {
	padding := strings.Repeat("d", 8<<10)
	body := `{"error":{"message":"content filter triggered","type":"invalid_request_error","detail":"` +
		padding + `"}}`

	err := statusError(answer(400, strings.NewReader(body)))
	if err == nil {
		t.Fatal("want an error")
	}
	got := err.Error()
	if !strings.Contains(got, "content filter triggered") {
		t.Errorf("provider message lost: %s", got)
	}
	if strings.Contains(got, `{"error"`) {
		t.Errorf("body was quoted raw instead of parsed: %.120s", got)
	}
	if strings.Contains(got, padding[:64]) {
		t.Errorf("padding leaked into the error: %.120s", got)
	}
}
