package googleai

import (
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
)

type validationRoundTripper func(*http.Request) (*http.Response, error)

func (fn validationRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	return fn(req)
}

func googleOKResponse() *http.Response {
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": {"application/json"}},
		Body: io.NopCloser(strings.NewReader(
			`{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{}}`)),
	}
}

func TestAnUnknownEffortIsRefusedBeforeTheRequestIsSent(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"gemini-2.0-flash", "gemma-4-31b-it", "gemini-2.5-flash"} {
		t.Run(model, func(t *testing.T) {
			t.Parallel()

			var calls atomic.Int32
			rt := validationRoundTripper(func(req *http.Request) (*http.Response, error) {
				calls.Add(1)
				_, _ = io.Copy(io.Discard, req.Body)
				return googleOKResponse(), nil
			})
			llm, err := New(t.Context(), WithAPIKey("test-key"), WithDefaultModel(model),
				WithHTTPClient(&http.Client{Transport: rt}))
			require.NoError(t, err)

			_, err = llm.GenerateContent(t.Context(),
				[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
				llms.WithReasoning("banana", 0))

			var apiErr *llms.Error
			require.ErrorAs(t, err, &apiErr)
			assert.Equal(t, llms.ErrCodeInvalidRequest, apiErr.Code)
			assert.Contains(t, apiErr.Message, "banana")
			assert.Zero(t, calls.Load())
		})
	}
}

func TestTheEffortNoneTurnsThinkingOffOnGoogleAI(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		model string
		want  map[string]any
	}{
		{"gemma-4-31b-it", map[string]any{"thinkingLevel": "MINIMAL"}},
		{"gemini-2.5-flash", map[string]any{"thinkingBudget": float64(0)}},
	} {
		t.Run(tc.model, func(t *testing.T) {
			t.Parallel()

			var body map[string]any
			rt := validationRoundTripper(func(req *http.Request) (*http.Response, error) {
				raw, _ := io.ReadAll(req.Body)
				_ = json.Unmarshal(raw, &body)
				return googleOKResponse(), nil
			})
			llm, err := New(t.Context(), WithAPIKey("test-key"), WithDefaultModel(tc.model),
				WithHTTPClient(&http.Client{Transport: rt}))
			require.NoError(t, err)

			resp, err := llm.GenerateContent(t.Context(),
				[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
				llms.WithReasoning(llms.ReasoningEffort("none"), 0))
			require.NoError(t, err)

			cfg, _ := body["generationConfig"].(map[string]any)
			assert.Equal(t, tc.want, cfg["thinkingConfig"])
			assert.Empty(t, resp.Warnings)
		})
	}
}
