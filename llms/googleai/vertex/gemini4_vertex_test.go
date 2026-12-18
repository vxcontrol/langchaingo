package vertex_test

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/googleai"
	"github.com/vxcontrol/langchaingo/llms/googleai/vertex"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

const stubVertexResponse = `{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},` +
	`"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1,"totalTokenCount":2}}`

type vertexStubTransport struct {
	mu   sync.Mutex
	urls []string
	body []byte
}

func (rt *vertexStubTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	rt.mu.Lock()
	defer rt.mu.Unlock()

	rt.urls = append(rt.urls, r.URL.String())
	if r.Body != nil {
		rt.body, _ = io.ReadAll(r.Body)
	}
	if strings.Contains(r.URL.Path, ":streamGenerateContent") {
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
			Body:       io.NopCloser(strings.NewReader("data: " + stubVertexResponse + "\n\n")),
		}, nil
	}
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"application/json"}},
		Body:       io.NopCloser(strings.NewReader(stubVertexResponse)),
	}, nil
}

func vertexSend(
	t *testing.T, model string, messages []llms.MessageContent, clientOpts []googleai.Option, callOpts ...llms.CallOption,
) (*vertexStubTransport, *llms.ContentResponse, error) {
	t.Helper()

	rt := &vertexStubTransport{}
	opts := append([]googleai.Option{
		googleai.WithCloudProject("hotel-desk"),
		googleai.WithCloudLocation("europe-west4"),
		googleai.WithDefaultModel(model),
		googleai.WithHTTPClient(&http.Client{Transport: rt}),
	}, clientOpts...)
	llm, err := vertex.New(context.Background(), opts...)
	require.NoError(t, err)

	resp, err := llm.GenerateContent(context.Background(), messages, callOpts...)
	return rt, resp, err
}

func TestVertexGemini4ThinkingBudgetAndLevels(t *testing.T) {
	t.Parallel()

	human := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}

	for _, tc := range []struct {
		model     string
		callOpt   llms.CallOption
		wantLevel string
		wantWarn  bool
	}{
		{"gemini-4-carbon", llms.WithReasoning(llms.ReasoningHigh, 0), "HIGH", false},
		{"gemini-4-carbon", llms.WithReasoning(llms.ReasoningXHigh, 0), "HIGH", true},
		{"gemini-4-carbon", llms.WithReasoning(llms.ReasoningNone, 4096), "HIGH", true},
		{"gemini-4-argon", llms.WithReasoning(llms.ReasoningMedium, 0), "MEDIUM", false},
		{"gemini-4-argon", llms.WithReasoning(llms.ReasoningNone, 1024), "LOW", true},
		{"gemini-4-hydrogen", llms.WithReasoning(llms.ReasoningXHigh, 0), "XHIGH", false},
		{"gemini-4-hydrogen", llms.WithReasoning(llms.ReasoningNone, 4096), "HIGH", true},
		{"gemini-4-neon", llms.WithReasoning(llms.ReasoningXHigh, 0), "XHIGH", false},
		{"gemini-4-neon", llms.WithReasoning(llms.ReasoningNone, 2200), "MEDIUM", true},
		{"gemini-4-helium", llms.WithReasoning(llms.ReasoningMinimal, 0), "MINIMAL", false},
		{"gemini-4-helium", llms.WithReasoning(llms.ReasoningXHigh, 0), "XHIGH", false},
		{"gemini-helium", llms.WithReasoning(llms.ReasoningXHigh, 0), "XHIGH", false},
	} {
		rt, resp, err := vertexSend(t, tc.model, human, nil, tc.callOpt, llms.WithMaxTokens(8192))
		require.NoError(t, err, tc.model)
		require.Len(t, rt.urls, 1)
		assert.Contains(t, rt.urls[0], "/v1beta1/projects/hotel-desk/locations/europe-west4/publishers/google/models/"+tc.model+":generateContent")

		var payload map[string]any
		require.NoError(t, json.Unmarshal(rt.body, &payload))
		cfg, _ := payload["generationConfig"].(map[string]any)
		thinking, _ := cfg["thinkingConfig"].(map[string]any)
		assert.Equal(t, map[string]any{"includeThoughts": true, "thinkingLevel": tc.wantLevel}, thinking, tc.model)
		assert.NotContains(t, string(rt.body), "thinkingBudget", tc.model)
		if tc.wantWarn {
			require.NotEmpty(t, resp.Warnings, tc.model)
		} else {
			assert.Empty(t, resp.Warnings, tc.model)
		}
	}
}

func TestVertexGemini4ThinkingOff(t *testing.T) {
	t.Parallel()

	human := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}

	for _, model := range []string{"gemini-4-carbon", "gemini-4-argon", "gemini-4-hydrogen", "gemini-4-neon"} {
		rt, _, err := vertexSend(t, model, human, nil, llms.WithReasoningDisabled())
		var refusal *reasoning.ErrReasoningOffUnsupported
		require.ErrorAs(t, err, &refusal, "%s on Vertex must refuse off before network", model)
		assert.Empty(t, rt.urls, model)
	}

	for _, model := range []string{"gemini-4-helium", "gemini-helium"} {
		rt, resp, err := vertexSend(t, model, human, nil, llms.WithReasoningDisabled())
		require.NoError(t, err, model)
		var payload map[string]any
		require.NoError(t, json.Unmarshal(rt.body, &payload))
		cfg, _ := payload["generationConfig"].(map[string]any)
		assert.Equal(t, map[string]any{"thinkingLevel": "MINIMAL"}, cfg["thinkingConfig"], model)
		require.NotEmpty(t, resp.Warnings, model)
	}
}

func TestVertexGemini4ThoughtSignaturePlaceholder(t *testing.T) {
	t.Parallel()

	const wantPlaceholder = "c2tpcF90aG91Z2h0X3NpZ25hdHVyZV92YWxpZGF0b3I="
	history := []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "run tool"),
		{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{
			llms.ToolCall{ID: "c1", Type: "function", FunctionCall: &llms.FunctionCall{Name: "lookup", Arguments: "{}"}},
		}},
		{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{
			llms.ToolCallResponse{ToolCallID: "c1", Name: "lookup", Content: "done"},
		}},
	}

	for _, model := range []string{
		"gemini-4-carbon", "gemini-4-argon", "gemini-4-hydrogen", "gemini-4-neon", "gemini-4-helium", "gemini-helium",
	} {
		rt, _, err := vertexSend(t, model, history, nil)
		require.NoError(t, err, model)
		var payload struct {
			Contents []struct {
				Parts []struct {
					FunctionCall     *struct{} `json:"functionCall"`
					ThoughtSignature string    `json:"thoughtSignature"`
				} `json:"parts"`
			} `json:"contents"`
		}
		require.NoError(t, json.Unmarshal(rt.body, &payload))
		var sigs []string
		for _, c := range payload.Contents {
			for _, p := range c.Parts {
				if p.FunctionCall != nil {
					sigs = append(sigs, p.ThoughtSignature)
				}
			}
		}
		assert.Equal(t, []string{wantPlaceholder}, sigs, model)
	}
}

func TestVertexGemini4NonStreamingOutputCeilings(t *testing.T) {
	t.Parallel()

	human := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}
	noopStream := llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil })

	for _, tc := range []struct {
		model    string
		asked    int
		stream   bool
		wantSent float64
	}{
		{"gemini-4-carbon", 40000, false, 32768},
		{"gemini-4-carbon", 40000, true, 40000},
		{"gemini-4-argon", 40000, false, 32768},
		{"gemini-4-hydrogen", 40000, false, 40000},
		{"gemini-4-hydrogen", 100000, false, 65536},
		{"gemini-4-neon", 100000, false, 65536},
		{"gemini-4-helium", 100000, false, 65536},
		{"gemini-helium", 100000, false, 65536},
	} {
		callOpts := []llms.CallOption{llms.WithMaxTokens(tc.asked)}
		if tc.stream {
			callOpts = append(callOpts, noopStream)
		}
		rt, _, err := vertexSend(t, tc.model, human, nil, callOpts...)
		require.NoError(t, err, tc.model)
		var payload map[string]any
		require.NoError(t, json.Unmarshal(rt.body, &payload))
		cfg, _ := payload["generationConfig"].(map[string]any)
		assert.Equal(t, tc.wantSent, cfg["maxOutputTokens"], "%s asked=%d stream=%v", tc.model, tc.asked, tc.stream)
	}
}
