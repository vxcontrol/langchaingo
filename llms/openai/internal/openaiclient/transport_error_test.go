package openaiclient

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/url"
	"os"
	"syscall"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
)

func TestASanitizedTransportErrorKeepsItsCauseForErrorsIs(t *testing.T) {
	t.Parallel()

	for _, cause := range []error{context.DeadlineExceeded, context.Canceled} {
		err := sanitizeHTTPError(&url.Error{Op: "Post", URL: "https://api.example.com/v1?key=secret", Err: cause})
		require.ErrorIs(t, err, cause)
		assert.NotContains(t, err.Error(), "secret")
	}
}

func TestASanitizedNetworkErrorNamesItsClass(t *testing.T) {
	t.Parallel()

	refused := &net.OpError{Op: "dial", Net: "tcp", Err: os.NewSyscallError("connect", syscall.ECONNREFUSED)}
	err := sanitizeHTTPError(&url.Error{Op: "Post", URL: "https://api.example.com/v1?key=secret", Err: refused})
	require.ErrorIs(t, err, syscall.ECONNREFUSED)
	assert.Equal(t, "network error: failed to reach API server: connection refused", err.Error())

	notFound := &net.DNSError{Err: "no such host", Name: "api.example.invalid", IsNotFound: true}
	err = sanitizeHTTPError(&url.Error{Op: "Post", URL: "https://api.example.invalid/v1?key=secret", Err: notFound})
	var dnsErr *net.DNSError
	require.True(t, errors.As(err, &dnsErr))
	assert.Equal(t, "network error: failed to reach API server: no such host", err.Error())
	var mapped *llms.Error
	require.ErrorAs(t, llms.NewErrorMapper("openai").Map(err), &mapped)
	assert.NotEqual(t, llms.ErrCodeResourceNotFound, mapped.Code)
}

func TestASanitizedTimeoutKeepsTheCallersCause(t *testing.T) {
	t.Parallel()

	cause := fmt.Errorf("call window spent: %w", context.DeadlineExceeded)
	err := sanitizeHTTPError(&url.Error{Op: "Post", URL: "https://api.example.com/v1?key=secret", Err: cause})

	require.ErrorIs(t, err, cause)
	require.ErrorIs(t, err, context.DeadlineExceeded)
	assert.NotContains(t, err.Error(), "secret")
}

func TestATransportThatNamesAnAddressKeepsItsSecrets(t *testing.T) {
	t.Parallel()

	proxy := &url.Error{Op: "Get", URL: "https://proxy.test/ticket?token=secret", Err: errors.New("no ticket")}
	err := sanitizeHTTPError(&url.Error{Op: "Post", URL: "https://api.example.com/v1", Err: fmt.Errorf("proxy: %w", proxy)})

	require.ErrorIs(t, err, proxy)
	assert.EqualError(t, err, `proxy: Get "https://proxy.test/ticket": no ticket`)
}

func TestTheAddressOfATransportsOwnRequestIsGivenWithoutItsSecrets(t *testing.T) {
	t.Parallel()

	for _, cause := range []error{context.DeadlineExceeded, context.Canceled, os.ErrDeadlineExceeded, syscall.ECONNREFUSED} {
		exchange := &url.Error{Op: "Post", URL: "https://auth.test/token?client_secret=secret", Err: cause}
		err := sanitizeHTTPError(&url.Error{Op: "Post", URL: "https://api.example.com/v1", Err: exchange})
		var failed *url.Error
		require.ErrorAs(t, err, &failed)
		require.ErrorIs(t, err, cause)
		assert.NotContains(t, failed.Error()+failed.URL, "secret")
	}
}

func TestAFailedSpeechRequestKeepsTheSecretsOfItsAddress(t *testing.T) {
	t.Parallel()

	for _, address := range []string{"http://127.0.0.1:1/?token=secret", "http://user:secret%Pass@host/v1"} {
		client, err := New("token", "tts-1", address, "", APITypeOpenAI, "", http.DefaultClient, "", nil, false, false, false)
		require.NoError(t, err)
		_, err = client.CreateTTS(t.Context(), &TTSRequest{Model: "tts-1", Input: "hi", Voice: "alloy"})
		require.Error(t, err)
		assert.NotContains(t, err.Error(), "secret", address)
	}
}
