package llms

import (
	"cmp"
	"context"
	"errors"
	"net"
	"net/http"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// spentNames are the codes and types vendors document for an empty balance, a quota or a
// spend limit; the numbers are Z.ai's and 1008 MiniMax's, Arrearage is Alibaba's and
// budget_exceeded LiteLLM's. OpenAI, Anthropic, Z.ai and Kimi send them with a 429.
var spentNames = regexp.MustCompile(`(?i)^(billing_error|insufficient_quota|credit_balance_exhausted|` +
	`exceeded_current_quota_error|arrearage|budget_exceeded|1008|1113|130[89]|131[014-9]|132[01])$|` +
	`_(spend|usage)_limit_(reached|exceeded)$`)

// codeByText holds refusals that come as a plain 400: Anthropic's empty balance and the spend
// limit its customer set, and OpenAI's answer when the thinking alone reached the output limit.
var codeByText = map[string]ErrorCode{
	"credit balance is too low": ErrCodeQuotaExceeded, "api usage limits": ErrCodeQuotaExceeded,
	"max_tokens or model output limit was reached": ErrCodeTruncated,
}

var refinedByText = map[string]ErrorCode{
	"billing hard limit": ErrCodeQuotaExceeded,
	"api key not valid":  ErrCodeAuthentication, "incorrect api key": ErrCodeAuthentication,
	"invalid api key": ErrCodeAuthentication, "api key not found": ErrCodeAuthentication,
}

var codeByName = map[string]ErrorCode{
	"authentication_error": ErrCodeAuthentication, "permission_error": ErrCodeAuthentication,
	"invalid_api_key": ErrCodeAuthentication, "api_key_invalid": ErrCodeAuthentication,
	"not_found_error": ErrCodeResourceNotFound, "model_not_found": ErrCodeResourceNotFound,
	"rate_limit_error": ErrCodeRateLimit, "rate_limit_exceeded": ErrCodeRateLimit, "slow_down": ErrCodeRateLimit,
	"context_length_exceeded": ErrCodeTokenLimit, "request_too_large": ErrCodeTokenLimit,
	"timeout_error":    ErrCodeTimeout,
	"overloaded_error": ErrCodeProviderUnavailable, "server_is_overloaded": ErrCodeProviderUnavailable,
	"service_unavailable_error": ErrCodeProviderUnavailable,
}

// codeByNumber holds what MiniMax writes into an answer with the status 200, and the numbers
// of a passing failure of Z.ai, whose other meanings of 1000 and 1001 come beside a status.
var codeByNumber = map[string]ErrorCode{
	"1001": ErrCodeTimeout, "2066": ErrCodeTimeout, "1000": ErrCodeProviderUnavailable, "1024": ErrCodeProviderUnavailable,
	"1033": ErrCodeProviderUnavailable, "2064": ErrCodeProviderUnavailable,
	"1200": ErrCodeProviderUnavailable, "1230": ErrCodeProviderUnavailable, "1234": ErrCodeProviderUnavailable, "1302": ErrCodeRateLimit, "1305": ErrCodeProviderUnavailable,
	"1002": ErrCodeRateLimit, "1039": ErrCodeRateLimit, "1041": ErrCodeRateLimit, "1045": ErrCodeRateLimit,
	"2045": ErrCodeRateLimit, "2046": ErrCodeRateLimit, "2047": ErrCodeRateLimit, "2062": ErrCodeRateLimit,
	"1004": ErrCodeAuthentication, "2049": ErrCodeAuthentication, "2057": ErrCodeAuthentication,
	"2053": ErrCodeQuotaExceeded, "2056": ErrCodeQuotaExceeded, "2067": ErrCodeQuotaExceeded,
	"1026": ErrCodeContentFilter, "1027": ErrCodeContentFilter, "1046": ErrCodeContentFilter,
	"1042": ErrCodeInvalidRequest, "2013": ErrCodeInvalidRequest, "2014": ErrCodeInvalidRequest,
	"2022": ErrCodeResourceNotFound, "2061": ErrCodeResourceNotFound, "2068": ErrCodeResourceNotFound, "2069": ErrCodeResourceNotFound,
}

var codeByStatus = map[int]ErrorCode{
	http.StatusUnauthorized: ErrCodeAuthentication, http.StatusForbidden: ErrCodeAuthentication,
	http.StatusPaymentRequired: ErrCodeQuotaExceeded, http.StatusNotFound: ErrCodeResourceNotFound,
	http.StatusRequestTimeout: ErrCodeTimeout, http.StatusGatewayTimeout: ErrCodeTimeout,
	http.StatusRequestEntityTooLarge: ErrCodeTokenLimit, http.StatusTooManyRequests: ErrCodeRateLimit,
}

// ErrorCodeOf reads the standardized code of an error a call returned from its type: an
// *Error or a refusal the library typed, the caller's own cancel or deadline, the vendor's
// answer or an unreachable server. It is ErrCodeUnknown when no type tells.
func ErrorCodeOf(err error) ErrorCode {
	var (
		typed    *Error
		refusal  *ErrModelRefusal
		overflow *ErrContextOverflow
		answer   *APIError
		stream   *StreamError
		dial     *net.OpError
		lookup   *net.DNSError
		network  net.Error
	)
	switch {
	case errors.As(err, &typed):
		return typed.Code
	case errors.As(err, &refusal):
		return ErrCodeContentFilter
	case errors.As(err, &overflow):
		return ErrCodeTokenLimit
	case errors.Is(err, context.Canceled):
		return ErrCodeCanceled
	case errors.Is(err, context.DeadlineExceeded):
		return ErrCodeTimeout
	case errors.As(err, &answer):
		return refineByText(answer.Message, cmp.Or(
			codeOfNames(answer.Code, answer.Type), codeOfText(codeByText, answer.Message), codeOfStatus(answer.StatusCode)))
	case errors.As(err, &stream):
		return refineByText(stream.Message, codeOfStream(stream))
	case errors.As(err, &network) && network.Timeout():
		return ErrCodeTimeout
	case errors.As(err, &lookup), errors.As(err, &dial) && !dial.Timeout():
		return ErrCodeProviderUnavailable
	}
	return ErrCodeUnknown
}

func codeOfStream(stream *StreamError) ErrorCode {
	status, _ := strconv.Atoi(stream.Code)
	code := cmp.Or(codeOfNames(stream.Code, stream.Type), codeByNumber[stream.Code], codeOfText(codeByText, stream.Message), codeOfStatus(status))
	if code != ErrCodeUnknown {
		return code
	}
	switch cmp.Or(stream.Type, stream.Code) {
	case "invalid_request_error":
		return ErrCodeInvalidRequest
	case "api_error", "server_error":
		return ErrCodeProviderUnavailable
	}
	return code
}

func refineByText(message string, code ErrorCode) ErrorCode {
	if code != ErrCodeUnknown && code != ErrCodeInvalidRequest {
		return code
	}
	return cmp.Or(codeOfText(refinedByText, message), code)
}

func codeOfNames(names ...string) ErrorCode {
	if slices.ContainsFunc(names, spentNames.MatchString) {
		return ErrCodeQuotaExceeded
	}
	for _, name := range names {
		if code, ok := codeByName[strings.ToLower(name)]; ok {
			return code
		}
	}
	return ""
}

func codeOfText(codes map[string]ErrorCode, message string) ErrorCode {
	message = strings.ToLower(message)
	for text, code := range codes {
		if strings.Contains(message, text) {
			return code
		}
	}
	return ""
}

func codeOfStatus(status int) ErrorCode {
	code, known := codeByStatus[status]
	switch {
	case known:
		return code
	case status >= 600:
		return ErrCodeUnknown
	case status >= http.StatusInternalServerError:
		return ErrCodeProviderUnavailable
	case status >= http.StatusBadRequest:
		return ErrCodeInvalidRequest
	}
	return ErrCodeUnknown
}
