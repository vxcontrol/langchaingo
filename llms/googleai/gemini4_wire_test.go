package googleai

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

const stubGemini4Response = `{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},` +
	`"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1,"totalTokenCount":2}}`

type recordingRoundTripper struct {
	mu       sync.Mutex
	postURLs []string
	getURLs  []string
	bodies   [][]byte
}

func (rt *recordingRoundTripper) RoundTrip(r *http.Request) (*http.Response, error) {
	rt.mu.Lock()
	defer rt.mu.Unlock()

	if r.Method == http.MethodGet {
		rt.getURLs = append(rt.getURLs, r.URL.String())
		return &http.Response{
			StatusCode: http.StatusNotFound,
			Header:     http.Header{"Content-Type": []string{"application/json"}},
			Body:       io.NopCloser(strings.NewReader(`{"error":{"code":404,"message":"not found","status":"NOT_FOUND"}}`)),
		}, nil
	}

	var body []byte
	if r.Body != nil {
		body, _ = io.ReadAll(r.Body)
	}
	rt.postURLs = append(rt.postURLs, r.URL.String())
	rt.bodies = append(rt.bodies, body)

	if strings.Contains(r.URL.Path, ":streamGenerateContent") {
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
			Body:       io.NopCloser(strings.NewReader("data: " + stubGemini4Response + "\n\n")),
		}, nil
	}

	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"application/json"}},
		Body:       io.NopCloser(strings.NewReader(stubGemini4Response)),
	}, nil
}

func (rt *recordingRoundTripper) lastPayload(t *testing.T) (string, map[string]any) {
	t.Helper()
	rt.mu.Lock()
	defer rt.mu.Unlock()
	require.NotEmpty(t, rt.bodies, "expected a POST request to reach the transport")
	var payload map[string]any
	require.NoError(t, json.Unmarshal(rt.bodies[len(rt.bodies)-1], &payload))
	return rt.postURLs[len(rt.postURLs)-1], payload
}

func callGemini4Wire(
	t *testing.T, model string, messages []llms.MessageContent, clientOpts []Option, callOpts ...llms.CallOption,
) (*recordingRoundTripper, *llms.ContentResponse, error) {
	t.Helper()

	rt := &recordingRoundTripper{}
	opts := append([]Option{
		WithAPIKey("unit-test-key"),
		WithDefaultModel(model),
		WithHTTPClient(&http.Client{Transport: rt}),
	}, clientOpts...)
	llm, err := New(context.Background(), opts...)
	require.NoError(t, err)

	resp, err := llm.GenerateContent(context.Background(), messages, callOpts...)
	return rt, resp, err
}

func callGemini4Single(
	t *testing.T, model string, clientOpts []Option, callOpts ...llms.CallOption,
) (string, map[string]any, *llms.ContentResponse, *recordingRoundTripper) {
	t.Helper()

	rt, resp, err := callGemini4Wire(t, model,
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
		clientOpts, callOpts...)
	require.NoError(t, err, model)
	url, payload := rt.lastPayload(t)
	cfg, _ := payload["generationConfig"].(map[string]any)
	return url, cfg, resp, rt
}

func TestGemini4ThinkingLevelsReachTheWire(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		model        string
		effort       llms.ReasoningEffort
		wantLevel    string
		wantWarnKind llms.WarningKind
	}{
		{"gemini-4-carbon", llms.ReasoningLow, "LOW", ""},
		{"gemini-4-carbon", llms.ReasoningMedium, "MEDIUM", ""},
		{"gemini-4-carbon", llms.ReasoningHigh, "HIGH", ""},
		{"gemini-4-carbon", llms.ReasoningMinimal, "LOW", llms.WarningSubstitute},
		{"gemini-4-carbon", llms.ReasoningXHigh, "HIGH", llms.WarningSubstitute},
		{"gemini-4-carbon", llms.ReasoningMax, "HIGH", llms.WarningSubstitute},

		{"gemini-4-argon", llms.ReasoningLow, "LOW", ""},
		{"gemini-4-argon", llms.ReasoningMedium, "MEDIUM", ""},
		{"gemini-4-argon", llms.ReasoningHigh, "HIGH", ""},
		{"gemini-4-argon", llms.ReasoningMinimal, "LOW", llms.WarningSubstitute},
		{"gemini-4-argon", llms.ReasoningXHigh, "HIGH", llms.WarningSubstitute},

		{"gemini-4-hydrogen", llms.ReasoningLow, "LOW", ""},
		{"gemini-4-hydrogen", llms.ReasoningMedium, "MEDIUM", ""},
		{"gemini-4-hydrogen", llms.ReasoningHigh, "HIGH", ""},
		{"gemini-4-hydrogen", llms.ReasoningXHigh, "XHIGH", ""},
		{"gemini-4-hydrogen", llms.ReasoningMinimal, "LOW", llms.WarningSubstitute},
		{"gemini-4-hydrogen", llms.ReasoningMax, "XHIGH", llms.WarningSubstitute},

		{"gemini-4-neon", llms.ReasoningLow, "LOW", ""},
		{"gemini-4-neon", llms.ReasoningMedium, "MEDIUM", ""},
		{"gemini-4-neon", llms.ReasoningHigh, "HIGH", ""},
		{"gemini-4-neon", llms.ReasoningXHigh, "XHIGH", ""},
		{"gemini-4-neon", llms.ReasoningMinimal, "LOW", llms.WarningSubstitute},
		{"gemini-4-neon", llms.ReasoningMax, "XHIGH", llms.WarningSubstitute},

		{"gemini-4-helium", llms.ReasoningMinimal, "MINIMAL", ""},
		{"gemini-4-helium", llms.ReasoningLow, "LOW", ""},
		{"gemini-4-helium", llms.ReasoningMedium, "MEDIUM", ""},
		{"gemini-4-helium", llms.ReasoningHigh, "HIGH", ""},
		{"gemini-4-helium", llms.ReasoningXHigh, "XHIGH", ""},
		{"gemini-4-helium", llms.ReasoningMax, "XHIGH", llms.WarningSubstitute},

		{"gemini-helium", llms.ReasoningMinimal, "MINIMAL", ""},
		{"gemini-helium", llms.ReasoningLow, "LOW", ""},
		{"gemini-helium", llms.ReasoningMedium, "MEDIUM", ""},
		{"gemini-helium", llms.ReasoningHigh, "HIGH", ""},
		{"gemini-helium", llms.ReasoningXHigh, "XHIGH", ""},
		{"gemini-helium", llms.ReasoningMax, "XHIGH", llms.WarningSubstitute},

		{"gemini-3.8-flash", llms.ReasoningXHigh, "HIGH", llms.WarningSubstitute},
	} {
		t.Run(tc.model+"/"+string(tc.effort), func(t *testing.T) {
			t.Parallel()

			url, cfg, resp, rt := callGemini4Single(t, tc.model, nil,
				llms.WithReasoning(tc.effort, 0), llms.WithMaxTokens(8192))
			assert.Contains(t, url, "/models/"+tc.model+":generateContent", "model name must stay unchanged on the wire")
			assert.Empty(t, rt.getURLs, "%s is documented and must not trigger models.get", tc.model)

			thinking, _ := cfg["thinkingConfig"].(map[string]any)
			assert.Equal(t, map[string]any{"includeThoughts": true, "thinkingLevel": tc.wantLevel}, thinking)

			w, warned := googleWarningsByOption(resp.Warnings)["WithReasoning"]
			if tc.wantWarnKind == "" {
				assert.False(t, warned, "unexpected warning: %v", resp.Warnings)
			} else {
				require.True(t, warned, "expected %s warning, got %v", tc.wantWarnKind, resp.Warnings)
				assert.Equal(t, tc.wantWarnKind, w.Kind)
				assert.Equal(t, string(tc.effort), w.Asked)
				assert.Equal(t, tc.wantLevel, w.Sent)
			}
		})
	}
}

func TestGemini4AdaptiveThinkingDelegatesDepth(t *testing.T) {
	t.Parallel()

	for _, model := range []string{
		"gemini-4-carbon", "gemini-4-argon", "gemini-4-hydrogen", "gemini-4-neon", "gemini-4-helium", "gemini-helium",
	} {
		_, cfg, resp, _ := callGemini4Single(t, model, nil, llms.WithAdaptiveReasoning(""), llms.WithMaxTokens(8192))
		assert.Equal(t, map[string]any{"includeThoughts": true}, cfg["thinkingConfig"], model)
		assert.Empty(t, resp.Warnings, model)
	}
}

func TestGemini4ExplicitBudgetBecomesNearestLevel(t *testing.T) {
	t.Parallel()

	for _, model := range []string{
		"gemini-4-carbon", "gemini-4-argon", "gemini-4-hydrogen", "gemini-4-neon", "gemini-4-helium", "gemini-helium",
	} {
		for _, tc := range []struct {
			budget int
			want   string
		}{
			{1024, "LOW"},
			{2200, "MEDIUM"},
			{4096, "HIGH"},
		} {
			_, cfg, resp, _ := callGemini4Single(t, model, nil,
				llms.WithReasoning(llms.ReasoningNone, tc.budget), llms.WithMaxTokens(8192))
			thinking, _ := cfg["thinkingConfig"].(map[string]any)
			assert.Equal(t, map[string]any{"includeThoughts": true, "thinkingLevel": tc.want}, thinking,
				"%s budget %d", model, tc.budget)
			w, ok := googleWarningsByOption(resp.Warnings)["WithReasoning"]
			require.True(t, ok, "%s budget %d must warn, got %v", model, tc.budget, resp.Warnings)
			assert.Equal(t, llms.WarningSubstitute, w.Kind)
			assert.Equal(t, tc.want, w.Sent)
		}
	}
}

func TestGemini4ThinkingOffRefusedWhereDocumentedAndMinimalOnHelium(t *testing.T) {
	t.Parallel()

	human := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}

	for _, model := range []string{
		"gemini-4-carbon", "gemini-4-carbon-preview", "gemini-4-carbon-001", "gemini-4-carbon-2026-11-10",
		"models/gemini-4-carbon", "google/gemini-4-carbon",
		"gemini-4-argon", "gemini-4-argon-preview", "gemini-4-argon-001", "models/gemini-4-argon", "google/gemini-4-argon",
		"gemini-4-hydrogen", "gemini-4-hydrogen-preview", "gemini-4-hydrogen-001", "models/gemini-4-hydrogen", "google/gemini-4-hydrogen",
		"gemini-4-neon", "gemini-4-neon-preview", "gemini-4-neon-001", "models/gemini-4-neon", "google/gemini-4-neon",
	} {
		rt, _, err := callGemini4Wire(t, model, human, nil, llms.WithReasoningDisabled())
		var refusal *reasoning.ErrReasoningOffUnsupported
		require.ErrorAs(t, err, &refusal, "%s: off must be refused before any request", model)
		assert.Empty(t, rt.postURLs, "%s: refusal must happen before network", model)
		assert.Empty(t, rt.getURLs, "%s: documented model must not call models.get", model)
	}

	for _, model := range []string{
		"gemini-4-helium", "gemini-4-helium-preview", "gemini-4-helium-001", "models/gemini-4-helium", "google/gemini-4-helium",
		"gemini-helium", "gemini-helium-preview", "gemini-helium-001", "models/gemini-helium", "google/gemini-helium",
	} {
		_, cfg, resp, _ := callGemini4Single(t, model, nil, llms.WithReasoningDisabled())
		thinking, _ := cfg["thinkingConfig"].(map[string]any)
		assert.Equal(t, map[string]any{"thinkingLevel": "MINIMAL"}, thinking,
			"%s: off must send MINIMAL, never thinkingBudget: 0", model)
		w, ok := googleWarningsByOption(resp.Warnings)["WithReasoningDisabled"]
		require.True(t, ok, "%s: off floor must be reported, got %v", model, resp.Warnings)
		assert.Equal(t, llms.WarningSubstitute, w.Kind)
		assert.Equal(t, "off", w.Asked)
		assert.Equal(t, "minimal", w.Sent)
	}
}

func TestGemini4ThoughtSignaturePlaceholderReachesTheWire(t *testing.T) {
	t.Parallel()

	const wantPlaceholder = "c2tpcF90aG91Z2h0X3NpZ25hdHVyZV92YWxpZGF0b3I="
	history := []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "earlier"),
		toolTurn("a", nil),
		toolResult("a"),
		llms.TextParts(llms.ChatMessageTypeHuman, "current"),
		{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{
			llms.ToolCall{ID: "b1", Type: "function", FunctionCall: &llms.FunctionCall{Name: "f", Arguments: "{}"}},
			llms.ToolCall{ID: "b2", Type: "function", FunctionCall: &llms.FunctionCall{Name: "f", Arguments: "{}"}},
		}},
		{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{
			llms.ToolCallResponse{ToolCallID: "b1", Name: "f", Content: "1"},
			llms.ToolCallResponse{ToolCallID: "b2", Name: "f", Content: "2"},
		}},
		toolTurn("c", []byte("gemini-signature")),
		toolResult("c"),
	}

	for _, model := range []string{
		"gemini-4-carbon", "gemini-4-argon", "gemini-4-hydrogen", "gemini-4-neon", "gemini-4-helium", "gemini-helium",
	} {
		rt, _, err := callGemini4Wire(t, model, history, nil)
		require.NoError(t, err, model)
		_, payload := rt.lastPayload(t)
		raw, err := json.Marshal(payload)
		require.NoError(t, err)
		var sent struct {
			Contents []struct {
				Parts []struct {
					FunctionCall     *struct{} `json:"functionCall"`
					ThoughtSignature string    `json:"thoughtSignature"`
				} `json:"parts"`
			} `json:"contents"`
		}
		require.NoError(t, json.Unmarshal(raw, &sent))
		var sigs []string
		for _, c := range sent.Contents {
			for _, p := range c.Parts {
				if p.FunctionCall != nil {
					sigs = append(sigs, p.ThoughtSignature)
				}
			}
		}
		assert.Equal(t, []string{"", wantPlaceholder, "", "Z2VtaW5pLXNpZ25hdHVyZQ=="}, sigs, model)
	}
}

func TestGemini4NonStreamingOutputCeilings(t *testing.T) {
	t.Parallel()

	noopStream := llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil })

	for _, tc := range []struct {
		model     string
		asked     int
		stream    bool
		wantSent  float64
		wantClamp bool
	}{
		{"gemini-4-carbon", 40000, false, 32768, true},
		{"gemini-4-carbon", 32768, false, 32768, false},
		{"gemini-4-carbon", 40000, true, 40000, false},
		{"gemini-4-argon", 40000, false, 32768, true},
		{"gemini-4-argon", 40000, true, 40000, false},

		{"gemini-4-hydrogen", 40000, false, 40000, false},
		{"gemini-4-hydrogen", 65536, false, 65536, false},
		{"gemini-4-hydrogen", 100000, false, 65536, true},
		{"gemini-4-hydrogen", 100000, true, 100000, false},

		{"gemini-4-neon", 40000, false, 40000, false},
		{"gemini-4-neon", 100000, false, 65536, true},
		{"gemini-4-neon", 100000, true, 100000, false},

		{"gemini-4-helium", 65536, false, 65536, false},
		{"gemini-4-helium", 100000, false, 65536, true},
		{"gemini-4-helium", 100000, true, 100000, false},

		{"gemini-helium", 65536, false, 65536, false},
		{"gemini-helium", 100000, false, 65536, true},
		{"gemini-helium", 100000, true, 100000, false},
	} {
		callOpts := []llms.CallOption{llms.WithMaxTokens(tc.asked)}
		if tc.stream {
			callOpts = append(callOpts, noopStream)
		}
		_, cfg, resp, _ := callGemini4Single(t, tc.model, nil, callOpts...)
		assert.Equal(t, tc.wantSent, cfg["maxOutputTokens"], "%s asked=%d stream=%v", tc.model, tc.asked, tc.stream)

		w, warned := googleWarningsByOption(resp.Warnings)["WithMaxTokens"]
		if !tc.wantClamp {
			assert.False(t, warned, "%s asked=%d stream=%v: unexpected warning %v", tc.model, tc.asked, tc.stream, resp.Warnings)
		} else {
			require.True(t, warned, "%s asked=%d: expected clamp warning, got %v", tc.model, tc.asked, resp.Warnings)
			assert.Equal(t, llms.WarningClamp, w.Kind)
		}
	}
}

func TestGemini4SpellingsAndLaterReleaseInheritance(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		model     string
		wantLevel string
		wantLimit float64
	}{
		{"gemini-4-carbon-preview", "HIGH", 32768},
		{"gemini-4-carbon-001", "HIGH", 32768},
		{"gemini-4-carbon-2026-11-10", "HIGH", 32768},
		{"models/gemini-4-carbon", "HIGH", 32768},
		{"google/gemini-4-carbon", "HIGH", 32768},
		{"gemini-4-argon-preview", "HIGH", 32768},
		{"gemini-4-argon-001", "HIGH", 32768},
		{"models/gemini-4-argon", "HIGH", 32768},
		{"google/gemini-4-argon", "HIGH", 32768},

		{"gemini-4-hydrogen-preview", "XHIGH", 65536},
		{"gemini-4-hydrogen-001", "XHIGH", 65536},
		{"gemini-4-hydrogen-2026-11-12", "XHIGH", 65536},
		{"models/gemini-4-hydrogen", "XHIGH", 65536},
		{"google/gemini-4-hydrogen", "XHIGH", 65536},

		{"gemini-4-neon-preview", "XHIGH", 65536},
		{"gemini-4-neon-001", "XHIGH", 65536},
		{"gemini-4-neon-2026-11-18", "XHIGH", 65536},
		{"models/gemini-4-neon", "XHIGH", 65536},
		{"google/gemini-4-neon", "XHIGH", 65536},

		{"gemini-4-helium-preview", "XHIGH", 65536},
		{"gemini-4-helium-001", "XHIGH", 65536},
		{"models/gemini-4-helium", "XHIGH", 65536},
		{"google/gemini-4-helium", "XHIGH", 65536},
		{"gemini-helium-preview", "XHIGH", 65536},
		{"gemini-helium-001", "XHIGH", 65536},
		{"models/gemini-helium", "XHIGH", 65536},
		{"google/gemini-helium", "XHIGH", 65536},
	} {
		_, cfg, resp, _ := callGemini4Single(t, tc.model, nil,
			llms.WithReasoning(llms.ReasoningXHigh, 0), llms.WithMaxTokens(100000))
		thinking, _ := cfg["thinkingConfig"].(map[string]any)
		assert.Equal(t, tc.wantLevel, thinking["thinkingLevel"], tc.model)
		assert.Equal(t, tc.wantLimit, cfg["maxOutputTokens"], tc.model)
		for _, w := range resp.Warnings {
			assert.NotEqual(t, llms.WarningInherit, w.Kind, "%s is a listed release: %v", tc.model, w)
		}
	}

	for _, tc := range []struct {
		model     string
		wantLevel string
		wantLimit float64
		offSent   string
	}{
		{"gemini-4.1-carbon", "HIGH", 32768, ""},
		{"gemini-4.1-hydrogen", "XHIGH", 65536, ""},
		{"gemini-4.1-neon", "XHIGH", 65536, ""},
		{"gemini-5-neon", "XHIGH", 65536, ""},
		{"gemini-4.1-helium", "XHIGH", 65536, "MINIMAL"},
	} {
		_, cfg, resp, _ := callGemini4Single(t, tc.model, []Option{WithoutModelLookup()},
			llms.WithReasoning(llms.ReasoningXHigh, 0), llms.WithMaxTokens(100000))
		thinking, _ := cfg["thinkingConfig"].(map[string]any)
		assert.Equal(t, tc.wantLevel, thinking["thinkingLevel"], tc.model)
		assert.Equal(t, tc.wantLimit, cfg["maxOutputTokens"], tc.model)
		assert.Equal(t, llms.WarningInherit, googleWarningsByOption(resp.Warnings)["WithModel"].Kind, tc.model)

		_, offCfg, offResp, _ := callGemini4Single(t, tc.model, []Option{WithoutModelLookup()},
			llms.WithReasoningDisabled())
		if tc.offSent == "" {
			assert.NotContains(t, offCfg, "thinkingConfig", "%s: inherited refusal must not send a disable", tc.model)
			w := googleWarningsByOption(offResp.Warnings)["WithReasoningDisabled"]
			assert.Equal(t, llms.WarningInherit, w.Kind, tc.model)
			assert.Empty(t, w.Sent, tc.model)
		} else {
			offThinking, _ := offCfg["thinkingConfig"].(map[string]any)
			assert.Equal(t, tc.offSent, offThinking["thinkingLevel"], tc.model)
		}
	}
}

func TestGeminiHeliumAgreesWithGemini4OnPrefillAndPenalties(t *testing.T) {
	t.Parallel()

	endingOnModel := []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "finish"),
		llms.TextParts(llms.ChatMessageTypeAI, "the answer is"),
	}
	for _, model := range []string{"gemini-4-helium", "gemini-helium", "gemini-4-carbon", "gemini-4-argon"} {
		rt, _, err := callGemini4Wire(t, model, endingOnModel, nil)
		var refusal *reasoning.ErrAssistantPrefillUnsupported
		assert.True(t, errors.As(err, &refusal), "%s: got %v", model, err)
		assert.Empty(t, rt.postURLs, "%s: refusal must happen before network", model)
	}

	for _, model := range []string{"gemini-4-helium", "gemini-helium"} {
		_, cfg, resp, _ := callGemini4Single(t, model, nil,
			llms.WithCandidateCount(2), llms.WithFrequencyPenalty(0.5), llms.WithPresencePenalty(0.3))
		assert.NotContains(t, cfg, "candidateCount", model)
		assert.NotContains(t, cfg, "frequencyPenalty", model)
		assert.NotContains(t, cfg, "presencePenalty", model)
		warnings := googleWarningsByOption(resp.Warnings)
		assert.Equal(t, llms.WarningDrop, warnings["WithCandidateCount"].Kind, model)
		assert.Equal(t, llms.WarningDrop, warnings["WithFrequencyPenalty"].Kind, model)
		assert.Equal(t, llms.WarningDrop, warnings["WithPresencePenalty"].Kind, model)
	}
}
