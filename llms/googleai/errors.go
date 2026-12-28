package googleai

import (
	"errors"
	"strings"
	"time"

	"github.com/vxcontrol/langchaingo/internal/vendorerr"
	"github.com/vxcontrol/langchaingo/llms"

	"google.golang.org/genai"
)

// errorMapping represents a mapping from error patterns to error codes.
type errorMapping struct {
	patterns []string
	code     llms.ErrorCode
	message  string
}

// googleAIErrorMappings defines the error mappings for Google AI.
var googleAIErrorMappings = []errorMapping{
	{
		patterns: []string{"invalid api key", "api key not valid", "401"},
		code:     llms.ErrCodeAuthentication,
		message:  "Invalid or missing API key",
	},
	{
		patterns: []string{"quota exceeded", "rate limit", "429"},
		code:     llms.ErrCodeRateLimit,
		message:  "Rate limit or quota exceeded",
	},
	{
		patterns: []string{"model not found", "404"},
		code:     llms.ErrCodeResourceNotFound,
		message:  "Model not found",
	},
	{
		patterns: []string{"token limit", "context length"},
		code:     llms.ErrCodeTokenLimit,
		message:  "Token limit exceeded",
	},
	{
		patterns: []string{"harmful content", "safety"},
		code:     llms.ErrCodeContentFilter,
		message:  "Content blocked by safety filter",
	},
	{
		patterns: []string{"billing", "payment required"},
		code:     llms.ErrCodeQuotaExceeded,
		message:  "Billing quota exceeded",
	},
	{
		patterns: []string{"invalid request", "400"},
		code:     llms.ErrCodeInvalidRequest,
		message:  "Invalid request",
	},
	{
		patterns: []string{"service unavailable", "503"},
		code:     llms.ErrCodeProviderUnavailable,
		message:  "Google AI service temporarily unavailable",
	},
}

// MapError maps Google AI-specific errors to standardized error codes.
func MapError(err error) error {
	if err == nil {
		return nil
	}
	mapper := llms.NewErrorMapper("googleai")
	if mapped := mapper.MapTyped(err); mapped != nil {
		return mapped
	}

	errStr := strings.ToLower(err.Error())

	// Check each error mapping
	for _, mapping := range googleAIErrorMappings {
		for _, pattern := range mapping.patterns {
			if strings.Contains(errStr, pattern) {
				return llms.NewError(mapping.code, "googleai", mapping.message).WithCause(err)
			}
		}
	}

	// Use the generic error mapper for unrecognized errors
	return mapper.Map(err)
}

// answerError adds the type every door gives a vendor's answer to the SDK's own error,
// whose type and text stay.
type answerError struct {
	cause  error
	answer *llms.APIError
}

func (e *answerError) Error() string { return e.cause.Error() }

func (e *answerError) Unwrap() []error { return []error{e.cause, e.answer} }

func vendorRefusal(err error) error {
	var answer genai.APIError
	if !errors.As(err, &answer) {
		return vendorerr.Unsent(err)
	}
	typed := &answerError{cause: err, answer: &llms.APIError{
		StatusCode: answer.Code, Message: answer.Message, Type: answer.Status,
		Code: detailOf(answer.Details, "reason"), RetryAfter: retryDelay(answer.Details),
	}}
	return vendorerr.Classify(typed, answer.Code, answer.Message, nil)
}

func retryDelay(details []map[string]any) time.Duration {
	delay, _ := time.ParseDuration(detailOf(details, "retryDelay"))
	return max(delay, 0)
}

func detailOf(details []map[string]any, name string) string {
	for _, detail := range details {
		if text, ok := detail[name].(string); ok {
			return text
		}
	}
	return ""
}
