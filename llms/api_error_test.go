package llms

import (
	"net/http"
	"testing"
	"time"
)

func TestRetryAfterReadsSecondsAndDates(t *testing.T) {
	t.Parallel()

	now := time.Date(2026, 12, 19, 12, 0, 0, 0, time.UTC)
	for value, want := range map[string]time.Duration{
		"": 0, "3": 3 * time.Second, "1.5": 1500 * time.Millisecond, "0": 0, "-4": 0, "soon": 0,
		now.Add(90 * time.Second).Format(http.TimeFormat):  90 * time.Second,
		now.Add(-90 * time.Second).Format(http.TimeFormat): 0,
	} {
		header := http.Header{}
		header.Set("Retry-After", value)
		if got := RetryAfter(header, now); got != want {
			t.Errorf("Retry-After %q = %v, want %v", value, got, want)
		}
	}
}

func TestRetryAfterReadsMillisecondsFirst(t *testing.T) {
	now := time.Date(2026, time.December, 22, 0, 0, 0, 0, time.UTC)
	for _, tc := range []struct {
		ms, seconds string
		want        time.Duration
	}{
		{"1500", "20", 1500 * time.Millisecond},
		{"0", "20", 0},
		{"soon", "20", 20 * time.Second},
		{"-5", "20", 20 * time.Second},
		{"", "20", 20 * time.Second},
		{"250", "", 250 * time.Millisecond},
	} {
		header := http.Header{}
		header.Set("Retry-After-Ms", tc.ms)
		header.Set("Retry-After", tc.seconds)
		if got := RetryAfter(header, now); got != tc.want {
			t.Errorf("RetryAfter(ms %q, seconds %q) = %v, want %v", tc.ms, tc.seconds, got, tc.want)
		}
	}
}
