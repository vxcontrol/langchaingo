package llms

import (
	"fmt"
	"net/http"
	"time"
)

// APIError is the provider's answer with an HTTP error status, under the names the
// provider gave it.
type APIError struct {
	StatusCode int
	Message    string
	Type       string
	Code       string
	// RetryAfter is the pause the provider asked for, 0 when it named none.
	RetryAfter time.Duration
}

func (e *APIError) Error() string {
	text := fmt.Sprintf("API returned unexpected status code: %d", e.StatusCode)
	if e.Message == "" {
		return text
	}
	return text + ": " + e.Message
}

// RetryAfter reads the Retry-After header, seconds or a date.
func RetryAfter(header http.Header, now time.Time) time.Duration {
	value := header.Get("Retry-After")
	if pause, err := time.ParseDuration(value + "s"); err == nil {
		return max(pause, 0)
	}
	if at, err := http.ParseTime(value); err == nil {
		return max(at.Sub(now), 0)
	}
	return 0
}
