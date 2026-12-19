package openai

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

func TestOpenRouterReasoningOnTheHostAndTheGatewayRoute(t *testing.T) {
	t.Parallel()

	tools := llms.WithTools([]llms.Tool{weatherTool()})
	high := llms.WithReasoning(llms.ReasoningHigh, 0)
	off := llms.WithReasoningDisabled()
	budget := llms.WithReasoning("", 2048)

	roads := []struct{ baseURL, prefix string }{
		{"http://openrouter.ai/api/v1", ""},
		{"http://litellm.internal:4000/v1", "openrouter/"},
	}
	models := []struct {
		id        string
		refuseOff bool
	}{
		{"openai/gpt-6-luna", false},
		{"openai/gpt-6.3-astra", true},
		{"anthropic/claude-sonnet-5", false},
		{"anthropic/claude-opus-5.5", true},
		{"deepseek/deepseek-v4-pro", false},
		{"z-ai/glm-5.1", false},
		{"moonshotai/kimi-k3", false},
		{"qwen/qwen4-max", false},
		{"google/gemini-3.8-flash", true},
		{"mistralai/mistral-large-4-0", true},
		{"x-ai/grok-4.5", true},
	}

	for _, road := range roads {
		for _, model := range models {
			name := road.prefix + model.id
			for _, streamed := range []bool{false, true} {
				t.Run(road.baseURL+"/"+name+streamSuffix(streamed), func(t *testing.T) {
					t.Parallel()
					checkOpenRouterReasoning(t, road.baseURL, name, streamed, model.refuseOff, tools, high, off, budget)
				})
			}
		}
	}
}

func checkOpenRouterReasoning(
	t *testing.T, baseURL, name string, streamed, refuseOff bool,
	tools, high, off, budget llms.CallOption,
) {
	t.Helper()

	body, _, err := openRouterRecording(t, baseURL, name, streamed, off)
	if refuseOff {
		var refusal *reasoning.ErrReasoningOffUnsupported
		if !errors.As(err, &refusal) {
			t.Fatalf("off: want ErrReasoningOffUnsupported, got %v", err)
		}
		if body != nil {
			t.Fatal("off: the refusal must come before the network")
		}
	} else {
		if err != nil {
			t.Fatalf("off: %v", err)
		}
		if body["reasoning_effort"] != "none" {
			t.Errorf("off: reasoning_effort = %v", body["reasoning_effort"])
		}
		if _, ok := body["thinking"]; ok {
			t.Errorf("off: thinking object reached OpenRouter: %v", body)
		}
	}

	body, warnings, err := openRouterRecording(t, baseURL, name, streamed, high)
	if err != nil {
		t.Fatalf("high: %v", err)
	}
	if body["reasoning_effort"] != "high" {
		t.Errorf("high: reasoning_effort = %v", body["reasoning_effort"])
	}
	assertNothingLost(t, warnings, "WithReasoning")

	body, _, err = openRouterRecording(t, baseURL, name, streamed, tools, high)
	if err != nil {
		t.Fatalf("high with tools: %v", err)
	}
	if body["reasoning_effort"] != "high" {
		t.Errorf("high with tools: reasoning_effort = %v", body["reasoning_effort"])
	}
	if body["tools"] == nil {
		t.Error("high with tools: tools missing")
	}

	body, _, err = openRouterRecording(t, baseURL, name, streamed, tools)
	if err != nil {
		t.Fatalf("tools: %v", err)
	}
	if body["reasoning_effort"] == "none" {
		t.Error("tools without an effort must not switch thinking off")
	}

	body, warnings, err = openRouterRecording(t, baseURL, name, streamed, budget)
	if err != nil {
		t.Fatalf("budget: %v", err)
	}
	if _, ok := body["thinking_budget"]; !ok {
		if _, effort := body["reasoning_effort"]; !effort && !warnedOption(warnings, "WithReasoning") {
			t.Errorf("budget: lost without a warning: %v %v", body, warnings)
		}
	}
}

func streamSuffix(streamed bool) string {
	if streamed {
		return "/stream"
	}
	return ""
}

func warnedOption(warnings []llms.Warning, option string) bool {
	for _, w := range warnings {
		if w.Option == option {
			return true
		}
	}
	return false
}

func assertNothingLost(t *testing.T, warnings []llms.Warning, option string) {
	t.Helper()
	for _, w := range warnings {
		if w.Option == option && w.Kind == llms.WarningDrop {
			t.Errorf("%s dropped: %+v", option, w)
		}
	}
}

func openRouterRecording(
	t *testing.T, baseURL, model string, streamed bool, opts ...llms.CallOption,
) (map[string]any, []llms.Warning, error) {
	t.Helper()

	var raw []byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ = io.ReadAll(r.Body)
		if streamed {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: {\"id\":\"1\",\"object\":\"chat.completion.chunk\",\"model\":\"m\","+
				"\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n"+
				"data: [DONE]\n\n")
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"1","object":"chat.completion","created":1,"model":"m",`+
			`"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],`+
			`"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`)
	}))
	t.Cleanup(srv.Close)

	llm, err := New(WithBaseURL(baseURL), WithToken("token"), WithModel(model), WithHTTPClient(clientDialing(t, srv)))
	if err != nil {
		t.Fatalf("new client: %v", err)
	}
	call := opts
	if streamed {
		call = append(append([]llms.CallOption{}, opts...),
			llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))
	}
	resp, err := llm.GenerateContent(context.Background(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, call...)
	if raw == nil {
		return nil, nil, err
	}
	var body map[string]any
	if unmarshalErr := json.Unmarshal(raw, &body); unmarshalErr != nil {
		t.Fatalf("decode request: %v", unmarshalErr)
	}
	var warnings []llms.Warning
	if resp != nil {
		warnings = resp.Warnings
	}
	return body, warnings, err
}
