package llms

import (
	"errors"
	"fmt"
)

var (
	// ErrIncompleteStream reports a response stream that ended before its final
	// event; the response returned with it holds what arrived before the end.
	ErrIncompleteStream = errors.New("llms: response stream ended before its final event")

	// ErrStreamFailed reports an error the provider sent inside a response stream;
	// the response returned with it holds what arrived before the error.
	ErrStreamFailed = errors.New("llms: provider reported an error inside the response stream")

	// ErrToolCallUnparsed reports a tool call the provider left in the model's own
	// markup inside the text of the answer, which the response returned with it holds.
	// The markup is broken, so the call is not to be run from it: ask again.
	ErrToolCallUnparsed = errors.New("llms: provider returned the model's tool call as unparsed text")
)

// StreamError is an error the provider sent inside a response stream, under the
// names the provider gave it. It wraps ErrStreamFailed.
type StreamError struct {
	Message string
	Type    string
	Code    string
}

func (e *StreamError) Error() string {
	if e.Type == "" && e.Code == "" {
		return fmt.Sprintf("%v: %s", ErrStreamFailed, e.Message)
	}
	return fmt.Sprintf("%v: %s (type %q, code %q)", ErrStreamFailed, e.Message, e.Type, e.Code)
}

func (e *StreamError) Unwrap() error {
	return ErrStreamFailed
}
