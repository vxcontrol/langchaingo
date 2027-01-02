// Package vendorerr types the refusals a vendor documents for the history a
// request replays and for its size.
package vendorerr

import (
	"errors"
	"net"
	"net/http"
	"net/url"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/vxcontrol/langchaingo/llms"
)

var blockPosition = regexp.MustCompile(`messages\.(\d+)\.content\.\d+`)

var overflowTexts = []string{
	"prompt is too long", "maximum context length", "context_length_exceeded", "exceeds the maximum number of tokens allowed",
	"Input is too long for requested model",
}

// Classify returns err inside the llms type for the refusal the vendor's message
// names, or err itself. status is the HTTP status of the answer, 0 when unknown.
// origins[i] is the index, in the caller's messages, of the i-th message the
// door sent; nil when the door did not build the messages the vendor read.
func Classify(err error, status int, message string, origins []int) error {
	if status == http.StatusRequestEntityTooLarge || slices.ContainsFunc(overflowTexts, func(text string) bool {
		return strings.Contains(message, text)
	}) {
		return &llms.ErrContextOverflow{Cause: err}
	}
	fault, ok := historyFault(message)
	if !ok {
		return err
	}
	return &llms.ErrHistoryRejected{Fault: fault, Message: origin(message, origins), Cause: err}
}

// Called names the request an answer without a body belongs to: a base URL that lacks the
// vendor's path gives nothing else to go by.
func Called(resp *http.Response) string {
	if resp.Request == nil || resp.Request.URL == nil {
		return ""
	}
	address := *resp.Request.URL
	address.RawQuery = ""
	return resp.Request.Method + " " + address.Redacted()
}

// Unsent is the failure of a request that got no answer with its addresses written as Called
// writes them: the query, the password and an address that does not parse may hold a secret.
func Unsent(err error) error {
	failures := addressErrors(err)
	if len(failures) == 0 {
		return err
	}
	first, hidden := *failures[0], false
	slices.SortStableFunc(failures, func(a, b *url.Error) int { return len(b.URL) - len(a.URL) })
	said := err.Error()
	for _, failed := range failures {
		if _, parseErr := url.Parse(failed.URL); parseErr != nil {
			said = strings.ReplaceAll(said, failed.Error(), noAddress)
		}
	}
	for _, failed := range failures {
		clean, quoted := withoutSecrets(failed.URL), strconv.Quote(failed.URL)
		hidden = hidden || clean != failed.URL
		for _, written := range []string{quoted[1 : len(quoted)-1], failed.URL} {
			said = strings.ReplaceAll(said, written, clean)
		}
	}
	if !hidden {
		return err
	}
	first.URL, first.Err = withoutSecrets(first.URL), Unsent(first.Err)
	return &unsent{said: said, first: &first, cause: err}
}

const noAddress = "the address does not parse"

func withoutSecrets(address string) string {
	parsed, err := url.Parse(address)
	if err != nil {
		return noAddress
	}
	parsed.RawQuery = ""
	return parsed.Redacted()
}

func addressErrors(err error) []*url.Error {
	var found []*url.Error
	if failed, ok := err.(*url.Error); ok && failed.URL != "" { //nolint:errorlint // the tree is walked here
		found = append(found, failed)
	}
	switch wrapper := err.(type) { //nolint:errorlint // the tree is walked here
	case interface{ Unwrap() error }:
		return append(found, addressErrors(wrapper.Unwrap())...)
	case interface{ Unwrap() []error }:
		for _, each := range wrapper.Unwrap() {
			found = append(found, addressErrors(each)...)
		}
	}
	return found
}

type unsent struct {
	said  string
	first *url.Error
	cause error
}

func (e *unsent) Error() string { return e.said }

func (e *unsent) Unwrap() error { return e.cause }

func (e *unsent) Timeout() bool {
	var network net.Error
	return errors.As(e.cause, &network) && network.Timeout()
}

func (e *unsent) Temporary() bool {
	var network net.Error
	return errors.As(e.cause, &network) && network.Temporary() //nolint:staticcheck // net.Error asks for it
}

func (e *unsent) As(target any) bool {
	failed, ok := target.(**url.Error)
	if ok {
		*failed = e.first
	}
	return ok
}

func historyFault(message string) (llms.HistoryFault, bool) {
	switch {
	case strings.Contains(message, "`thinking` or `redacted_thinking` blocks in the latest assistant message cannot be modified"):
		return llms.HistoryThinkingModified, true
	case strings.Contains(message, "The block is bound to a different conversation"):
		return llms.HistoryPrefixChanged, true
	case strings.Contains(message, "Invalid `signature` in `thinking` block"),
		strings.Contains(message, "invalid_encrypted_content"):
		return llms.HistorySignatureInvalid, true
	}
	return "", false
}

func origin(message string, origins []int) int {
	match := blockPosition.FindStringSubmatch(message)
	if match == nil {
		return -1
	}
	i, err := strconv.Atoi(match[1])
	if err != nil || i >= len(origins) {
		return -1
	}
	return origins[i]
}
