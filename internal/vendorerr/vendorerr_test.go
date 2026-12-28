package vendorerr

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/url"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
)

func TestAPositionTheDoorCannotMapIsMinusOne(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		message string
		origins []int
	}{
		{"Invalid `signature` in `thinking` block", []int{1, 3}},
		{"messages.7.content.0: Invalid `signature` in `thinking` block", []int{1, 3}},
		{"messages.2.content.0: Invalid `signature` in `thinking` block", []int{1, 3}},
		{"messages.0.content.0: Invalid `signature` in `thinking` block", nil},
	} {
		var rejected *llms.ErrHistoryRejected
		require.ErrorAs(t, Classify(errors.New(tc.message), http.StatusBadRequest, tc.message, tc.origins), &rejected, tc.message)
		require.Equal(t, -1, rejected.Message, tc.message)
	}
}

func TestOnlyTheTooLargeStatusIsAnOverflow(t *testing.T) {
	t.Parallel()

	for _, status := range []int{
		http.StatusPreconditionFailed, http.StatusRequestURITooLong, http.StatusTooManyRequests,
		http.StatusInternalServerError, 529,
	} {
		err := errors.New("upstream error")
		require.Same(t, err, Classify(err, status, "upstream error", nil), "status %d", status)
	}
}

type exchangeError struct{ err error }

func (e *exchangeError) Error() string { return "the token exchange gave no answer: " + e.err.Error() }
func (e *exchangeError) Unwrap() error { return e.err }

// lateError is a client that gives up by its own time and names no address.
type lateError struct{ last error }

func (e *lateError) Error() string { return "gave up after 30s" }
func (e *lateError) Unwrap() error { return e.last }
func (*lateError) Timeout() bool   { return true }
func (*lateError) Temporary() bool { return true }

func TestAnUnsentRequestKeepsEverythingButTheSecretsOfItsAddresses(t *testing.T) {
	t.Parallel()

	refused := errors.New("connection refused")
	sent := &url.Error{Op: "Post", URL: "https://user:pa55@api.test/v1?token=secret", Err: refused}
	quoted := &url.Error{Op: "Post", URL: `https://api.test/v1?token=\secret`, Err: refused}
	unparsable := &url.Error{Op: "parse", URL: "http://user:secret%Pass@proxy", Err: errors.New("invalid URL escape")}
	for name, tc := range map[string]struct {
		err  error
		want string
	}{
		"the request": {sent, `Post "https://user:xxxxx@api.test/v1": connection refused`},
		"in the words of the caller's own client": {
			&exchangeError{fmt.Errorf("exchange: %w", sent)},
			`the token exchange gave no answer: exchange: Post "https://user:xxxxx@api.test/v1": connection refused`,
		},
		"an address that does not parse": {unparsable, "the address does not parse"},
		"behind a proxy whose address does not parse": {
			&url.Error{Op: "Post", URL: "https://api.test/v1", Err: unparsable}, `Post "https://api.test/v1": the address does not parse`,
		},
		"no address": {refused, "connection refused"},
		"in every attempt of a client that repeats": {
			errors.Join(sent, fmt.Errorf("again: %w", &url.Error{Op: "Post", URL: "https://api.test/v2?token=secret", Err: unparsable})),
			"Post \"https://user:xxxxx@api.test/v1\": connection refused\nagain: Post \"https://api.test/v2\": the address does not parse",
		},
		"an address that begins another one": {
			&url.Error{Op: "Post", URL: "https://user:pa55@api.test/v1", Err: fmt.Errorf("no ticket: %w", sent)},
			`Post "https://user:xxxxx@api.test/v1": no ticket: Post "https://user:xxxxx@api.test/v1": connection refused`,
		},
		"an address that is written otherwise in quotes": {
			fmt.Errorf("POST %s giving up: %w", quoted.URL, quoted),
			`POST https://api.test/v1 giving up: Post "https://api.test/v1": connection refused`,
		},
		"words that name no address": {&lateError{sent}, "gave up after 30s"},
		"in the words of a client that names it itself": {
			fmt.Errorf("POST %s giving up: %w", sent.URL, sent),
			`POST https://user:xxxxx@api.test/v1 giving up: Post "https://user:xxxxx@api.test/v1": connection refused`,
		},
	} {
		got := Unsent(tc.err)
		require.EqualError(t, got, tc.want, name)
		require.ErrorIs(t, got, tc.err, name)
		if failed := new(url.Error); errors.As(got, &failed) {
			require.NotContains(t, failed.Error()+failed.URL, "secret", name)
			require.NotContains(t, failed.Error()+failed.URL, "pa55", name)
		}
	}

	open := &url.Error{Op: "Post", URL: "https://api.test/v1", Err: refused}
	require.Same(t, open, Unsent(open))
}

func TestAnUnsentRequestIsStillATimeout(t *testing.T) {
	t.Parallel()

	late := &url.Error{Op: "Post", URL: "https://proxy.test/?token=secret", Err: context.DeadlineExceeded}
	var network net.Error
	require.ErrorAs(t, Unsent(&url.Error{Op: "Post", URL: "https://api.test/?token=secret", Err: late}), &network)
	require.True(t, network.Timeout())
	require.EqualError(t, network, `Post "https://api.test/": Post "https://proxy.test/": context deadline exceeded`)

	require.ErrorAs(t, Unsent(&lateError{&url.Error{Op: "Post", URL: "https://api.test/?token=secret", Err: errors.New("no route")}}), &network)
	require.True(t, network.Timeout())
	require.True(t, network.Temporary()) //nolint:staticcheck // net.Error asks for it
}

func TestEachVendorsWordsForAFullWindowAreAnOverflow(t *testing.T) {
	t.Parallel()

	for _, message := range []string{
		"prompt is too long: 215302 tokens > 200000 maximum",
		"This model's maximum context length is 131072 tokens.",
		"context_length_exceeded Your input exceeds the context window of this model.",
		"The input token count (1200000) exceeds the maximum number of tokens allowed (1048576).",
		"Input is too long for requested model.",
	} {
		var overflow *llms.ErrContextOverflow
		require.ErrorAs(t, Classify(errors.New(message), http.StatusBadRequest, message, nil), &overflow, message)
	}
}
