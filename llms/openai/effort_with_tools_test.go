package openai

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

func weatherTool() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:       "get_weather",
			Parameters: map[string]any{"type": "object"},
		},
	}
}

func weatherToolInTheExtraBody() llms.CallOption {
	return llms.WithExtraBody(map[string]any{"tools": []any{map[string]any{
		"type": "function", "function": map[string]any{"name": "get_weather", "parameters": map[string]any{"type": "object"}},
	}}})
}

func bodyForCall(t *testing.T, model string, opts ...llms.CallOption) string {
	t.Helper()

	const completion = `{"id":"x","object":"chat.completion","created":1,"model":"m",` +
		`"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],` +
		`"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`

	var body string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		body = string(b)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, completion)
	}))
	t.Cleanup(srv.Close)

	llm, err := New(WithBaseURL(srv.URL), WithToken("test"), WithModel(model))
	if err != nil {
		t.Fatalf("New() error: %v", err)
	}
	if _, err := llm.GenerateContent(context.Background(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, opts...); err != nil {
		t.Fatalf("GenerateContent() error: %v", err)
	}
	return body
}

func TestEffortAndToolsOnTheWire(t *testing.T) {
	t.Parallel()

	tools := llms.WithTools([]llms.Tool{weatherTool()})
	high := llms.WithReasoning(llms.ReasoningHigh, 0)

	for _, tc := range []struct {
		name   string
		model  string
		opts   []llms.CallOption
		want   string
		absent bool
	}{
		{"5.6 with tools and no request still sends none", "gpt-5.6-sol",
			[]llms.CallOption{tools}, `"reasoning_effort":"none"`, false},
		{"5.6 with tools in the extra body still sends none", "gpt-5.6-sol",
			[]llms.CallOption{weatherToolInTheExtraBody()}, `"reasoning_effort":"none"`, false},
		{"6-sol with tools in the extra body still sends none", "gpt-6-sol",
			[]llms.CallOption{weatherToolInTheExtraBody()}, `"reasoning_effort":"none"`, false},
		{"5.6 without tools keeps the level", "gpt-5.6-sol",
			[]llms.CallOption{high}, `"reasoning_effort":"high"`, false},
		{"6-sol with tools and no request still sends none", "gpt-6-sol",
			[]llms.CallOption{tools}, `"reasoning_effort":"none"`, false},
		{"6-luna with tools and no request still sends none", "gpt-6-luna",
			[]llms.CallOption{tools}, `"reasoning_effort":"none"`, false},
		{"6-sol without tools keeps the level", "gpt-6-sol",
			[]llms.CallOption{high}, `"reasoning_effort":"high"`, false},
		{"5.5 without tools keeps the level", "gpt-5.5",
			[]llms.CallOption{high}, `"reasoning_effort":"high"`, false},
		{"5.2 with tools keeps the level", "gpt-5.2",
			[]llms.CallOption{tools, high}, `"reasoning_effort":"high"`, false},
		{"gpt-4o never gets the field", "gpt-4o",
			[]llms.CallOption{high}, `"reasoning_effort"`, true},
		{"gpt-4o with tools also omits it", "gpt-4o",
			[]llms.CallOption{tools, high}, `"reasoning_effort"`, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			sent, _ := hostCall(t, azureV1, tc.model, tc.opts...)
			raw, _ := json.Marshal(sent)
			body := string(raw)
			if got := strings.Contains(body, tc.want); got == tc.absent {
				verb := "does not contain"
				if tc.absent {
					verb = "contains"
				}
				t.Errorf("request body %s %s\nbody: %s", verb, tc.want, body)
			}
		})
	}
}

func TestToolsThatCostAModelItsThinkingAreReported(t *testing.T) {
	t.Parallel()

	const gateway = "http://litellm.internal/v1"
	tools := llms.WithTools([]llms.Tool{weatherTool()})
	body, warnings := hostCall(t, azureV1, "gpt-6-luna", tools)
	if body["reasoning_effort"] != "none" || warnings["WithTools"].Sent != "none" {
		t.Errorf("effort %v, warnings %v", body["reasoning_effort"], warnings)
	}
	for model, opts := range map[string][]llms.CallOption{
		"openai/gpt-6-luna":       {tools, llms.WithReasoningDisabled()},
		"openai/gpt-5.4-mini":     {tools},
		"openai/gpt-5.6-terra":    nil,
		"openai/gpt-6.3-astra":    {tools},
		"deepseek/deepseek-flash": {tools},
	} {
		if _, warnings := hostCall(t, gateway, model, opts...); warnings["WithTools"].Option != "" {
			t.Errorf("%s: %v", model, warnings)
		}
	}
}

func TestAGatewayThatMovesToolCallsToResponsesKeepsTheThinking(t *testing.T) {
	t.Parallel()

	const gateway = "http://litellm.internal/v1"
	tools := llms.WithTools([]llms.Tool{weatherTool()})
	high := llms.WithReasoning(llms.ReasoningHigh, 0)
	for _, model := range []string{"gpt-5.4-mini", "gpt-5.5", "gpt-5.6-terra", "gpt-6-sol", "gpt-6-luna"} {
		for _, route := range []string{"openai/", "azure/"} {
			body, warnings := hostCall(t, gateway, route+model, tools, high)
			assert.Equal(t, "high", body["reasoning_effort"], route+model)
			assert.Empty(t, warnings, route+model)

			body, warnings = hostCall(t, gateway, route+model, tools)
			assert.NotContains(t, body, "reasoning_effort", route+model)
			assert.Empty(t, warnings, route+model)

			body, _ = hostCall(t, gateway, route+model, tools, llms.WithReasoningDisabled())
			assert.Equal(t, "none", body["reasoning_effort"], route+model)
		}

		body, _ := hostCall(t, "http://proxy.internal/v1", model, tools, high)
		assert.Equal(t, "high", body["reasoning_effort"], "a private host may serve the pair: %s", model)

		_, err := newUnitLLM(t, WithBaseURL("https://api.orcarouter.ai/v1"), WithModel("openai/"+model), WithHTTPClient(&bodyDoer{})).
			GenerateContent(context.Background(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, tools, high)
		var refused *reasoning.ErrEffortWithTools
		assert.ErrorAs(t, err, &refused, model)
	}
}

type refusingProxy struct {
	bodies      [][]byte
	serves      bool
	refusesNone bool
	refusal     string
}

const toolsRefusal = "Function tools with reasoning_effort are not supported for gpt-6-sol in /v1/chat/completions. " +
	"To use function tools, use /v1/responses or set reasoning_effort to 'none'."

func (p *refusingProxy) Do(req *http.Request) (*http.Response, error) {
	body, _ := io.ReadAll(req.Body)
	p.bodies = append(p.bodies, body)
	refusal := ""
	switch thinks := !strings.Contains(string(body), `"reasoning_effort":"none"`); {
	case thinks && !p.serves:
		refusal = cmp.Or(p.refusal, toolsRefusal)
	case !thinks && p.refusesNone:
		refusal = "Unsupported value: 'reasoning_effort' does not support 'none' with this model."
	}
	if refusal != "" {
		return &http.Response{StatusCode: http.StatusBadRequest, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(
			`{"error":{"message":"` + refusal + `","type":"invalid_request_error"}}`))}, nil
	}
	return (&bodyDoer{}).Do(req)
}

func TestAPrivateHostLosesThinkingBesideToolsOnlyAfterItRefuses(t *testing.T) {
	t.Parallel()

	ask := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}
	tools := llms.WithTools([]llms.Tool{weatherTool()})

	gateway := &refusingProxy{serves: true}
	resp, err := newUnitLLM(t, WithBaseURL("http://litellm.internal/v1"), WithModel("gpt-6-sol"), WithHTTPClient(gateway)).
		GenerateContent(context.Background(), ask, tools)
	require.NoError(t, err)
	require.Len(t, gateway.bodies, 1)
	assert.NotContains(t, string(gateway.bodies[0]), "reasoning_effort")
	assert.Empty(t, resp.Warnings)

	proxy := &refusingProxy{}
	llm := newUnitLLM(t, WithBaseURL("http://proxy.internal/v1"), WithModel("gpt-6-sol"), WithHTTPClient(proxy))
	for _, calls := range []int{2, 3} {
		resp, err = llm.GenerateContent(context.Background(), ask, tools)
		require.NoError(t, err)
		require.Len(t, proxy.bodies, calls, "the refusal is asked for once")
		assert.Contains(t, string(proxy.bodies[calls-1]), `"reasoning_effort":"none"`)
		require.Len(t, resp.Warnings, 1)
		assert.Equal(t, "none", resp.Warnings[0].Sent)
	}

	_, err = llm.GenerateContent(context.Background(), ask, tools, llms.WithReasoning(llms.ReasoningHigh, 0))
	var refused *reasoning.ErrEffortWithTools
	require.ErrorAs(t, err, &refused, "an effort the proxy is known to refuse stays local")

	_, err = newUnitLLM(t, WithBaseURL("http://proxy.internal/v1"), WithModel("gpt-6-sol"), WithHTTPClient(&refusingProxy{})).
		GenerateContent(context.Background(), ask, tools, llms.WithReasoning(llms.ReasoningHigh, 0))
	require.ErrorContains(t, err, toolsRefusal, "an effort that was asked for is not dropped")

	ofTheListener := &llms.APIError{StatusCode: http.StatusBadRequest, Message: toolsRefusal}
	answering := &refusingProxy{serves: true}
	_, err = newUnitLLM(t, WithBaseURL("http://proxy.internal/v1"), WithModel("gpt-6-sol"), WithHTTPClient(answering)).
		GenerateContent(context.Background(), ask, tools, llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return ofTheListener }))
	require.ErrorIs(t, err, ofTheListener)
	assert.Len(t, answering.bodies, 1, "the listener's error is no refusal of the host")

	other := &refusingProxy{refusal: "Invalid 'tools[0].function.name'"}
	_, err = newUnitLLM(t, WithBaseURL("http://proxy.internal/v1"), WithModel("gpt-6-sol"), WithHTTPClient(other)).
		GenerateContent(context.Background(), ask, tools)
	require.ErrorContains(t, err, other.refusal)
	assert.Len(t, other.bodies, 1, "another refusal says nothing about thinking")
}

func TestARefusedModelIsSentThinkingOffFromTheNextCallOn(t *testing.T) {
	t.Parallel()

	ask := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}
	opts := []llms.CallOption{
		llms.WithTools([]llms.Tool{weatherTool(), {Type: "function"}}), llms.WithTemperature(0.3), llms.WithTopP(0.8),
	}
	for _, model := range []string{"gpt-5.4", "gpt-5.5", "gpt-5.6-terra", "gpt-6-luna", "my-deployment"} {
		t.Run(model, func(t *testing.T) {
			t.Parallel()

			proxy := &refusingProxy{}
			llm := newUnitLLM(t, WithBaseURL("http://proxy.internal/v1"), WithModel(model), WithHTTPClient(proxy))
			resent, err := llm.GenerateContent(t.Context(), ask, opts...)
			require.NoError(t, err)
			next, err := llm.GenerateContent(t.Context(), ask, opts...)
			require.NoError(t, err)

			require.Len(t, proxy.bodies, 3, "the refusal is asked for once")
			assert.JSONEq(t, string(proxy.bodies[2]), string(proxy.bodies[1]))
			assert.Equal(t, next.Warnings, resent.Warnings)
			var body map[string]any
			require.NoError(t, json.Unmarshal(proxy.bodies[1], &body))
			assert.Equal(t, "none", body["reasoning_effort"])
			assert.InDelta(t, 0.3, body["temperature"], 1e-9)
			assert.InDelta(t, 0.8, body["top_p"], 1e-9)
			require.Len(t, resent.Warnings, 2)
			assert.Equal(t, "1 tools", resent.Warnings[0].Asked)
			assert.Equal(t, "none", resent.Warnings[1].Sent)
		})
	}
}

func TestAnOffTheTablesCannotWriteIsWrittenOnceTheServerNamesItsSwitch(t *testing.T) {
	t.Parallel()

	ask := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}
	tools := llms.WithTools([]llms.Tool{weatherTool()})
	proxy := &refusingProxy{}
	llm := newUnitLLM(t, WithBaseURL(azureV1), WithModel("my-deployment"), WithHTTPClient(proxy))
	for calls := 2; calls <= 3; calls++ {
		resp, err := llm.GenerateContent(t.Context(), ask, tools, llms.WithReasoningDisabled())
		require.NoError(t, err)
		require.Len(t, proxy.bodies, calls, "the refusal is asked for once")
		assert.Contains(t, string(proxy.bodies[calls-1]), `"reasoning_effort":"none"`)
		assert.Empty(t, resp.Warnings)
	}
}

func TestAfterARefusalOnlyTheDefaultThinkingIsSwitchedOff(t *testing.T) {
	t.Parallel()

	ask := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}
	tools := llms.WithTools([]llms.Tool{weatherTool()})
	proxy := &refusingProxy{}
	llm := newUnitLLM(t, WithBaseURL("http://proxy.internal/v1"), WithModel("my-deployment"), WithHTTPClient(proxy))
	_, err := llm.GenerateContent(t.Context(), ask, tools, llms.WithExtraBody(map[string]any{"enable_thinking": false}))
	require.NoError(t, err)
	require.Len(t, proxy.bodies, 2)
	assert.Contains(t, string(proxy.bodies[1]), `"reasoning_effort":"none"`, "a key of another vendor sets no effort")

	_, err = llm.GenerateContent(t.Context(), ask, tools, llms.WithReasoning(llms.ReasoningHigh, 0))
	require.ErrorContains(t, err, toolsRefusal)
	require.Len(t, proxy.bodies, 3)
	assert.Contains(t, string(proxy.bodies[2]), `"reasoning_effort":"high"`, "the proxy decides about an effort asked of a name no table lists")
}

func TestARefusalThatThinkingOffCannotAnswerComesBackAtOnce(t *testing.T) {
	t.Parallel()

	ask := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}
	tools := llms.WithTools([]llms.Tool{weatherTool()})
	for _, model := range []string{
		"gpt-5-mini", "gpt-6-astra", "gpt-6.1-sol", "gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.3-astra", "gpt-6.3-sol",
	} {
		t.Run(model, func(t *testing.T) {
			t.Parallel()

			proxy := &refusingProxy{refusesNone: true}
			llm := newUnitLLM(t, WithBaseURL("http://proxy.internal/v1"), WithModel(model), WithHTTPClient(proxy))
			for calls := 1; calls <= 2; calls++ {
				_, err := llm.GenerateContent(t.Context(), ask, tools)
				require.ErrorContains(t, err, toolsRefusal)
				require.Len(t, proxy.bodies, calls)
			}
		})
	}

	for name, extra := range map[string]map[string]any{
		"an effort":        {"reasoning_effort": "high"},
		"a nested effort":  {"reasoning": map[string]any{"effort": "high"}},
		"a spelled effort": {"reasoning_effort": llms.ReasoningHigh},
	} {
		t.Run(name+" in the extra body", func(t *testing.T) {
			t.Parallel()

			proxy := &refusingProxy{}
			llm := newUnitLLM(t, WithBaseURL("http://proxy.internal/v1"), WithModel("gpt-6-sol"), WithHTTPClient(proxy))
			_, err := llm.GenerateContent(t.Context(), ask, tools, llms.WithExtraBody(extra))
			require.ErrorContains(t, err, toolsRefusal)
			require.Len(t, proxy.bodies, 1, "an effort that was asked for is not dropped")

			_, err = llm.GenerateContent(t.Context(), ask, tools)
			require.NoError(t, err)
			_, err = llm.GenerateContent(t.Context(), ask, tools, llms.WithExtraBody(extra))
			require.ErrorContains(t, err, toolsRefusal)
			require.Len(t, proxy.bodies, 4)
			assert.JSONEq(t, string(proxy.bodies[0]), string(proxy.bodies[3]))
			assert.Empty(t, llms.WarningsOf(err), "nothing was switched off")
		})
	}
}

func TestDashScopeThinkingBudgetOnTheWire(t *testing.T) { //nolint:funlen // table-driven test
	t.Parallel()

	for _, tc := range []struct {
		name   string
		model  string
		opt    llms.CallOption
		want   string
		absent bool
	}{
		{"budget is sent instead of effort", "dashscope/qwen3.8-max",
			llms.WithReasoning(llms.ReasoningLow, 4096), `"thinking_budget":4096`, false},
		{"effort is omitted when a budget is set", "dashscope/qwen3.8-max",
			llms.WithReasoning(llms.ReasoningLow, 4096), `"reasoning_effort"`, true},
		{"without a budget, effort is sent", "dashscope/qwen3.8-max",
			llms.WithReasoning(llms.ReasoningLow, 0), `"reasoning_effort":"low"`, false},
		{"without a budget, the budget field is absent", "dashscope/qwen3.8-max",
			llms.WithReasoning(llms.ReasoningLow, 0), `"thinking_budget"`, true},
		{"3.7 also takes a budget", "dashscope/qwen3.7-plus",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget":2048`, false},
		{"qwen-plus takes a budget", "dashscope/qwen-plus",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget":2048`, false},
		{"qwen-flash takes a budget", "dashscope/qwen-flash",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget":2048`, false},
		{"qwen3-max takes a budget", "dashscope/qwen3-max",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget":2048`, false},
		{"qwen3-vl-plus takes a budget", "dashscope/qwen3-vl-plus",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget":2048`, false},
		{"qwen3-vl-flash takes a budget", "dashscope/qwen3-vl-flash",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget":2048`, false},
		{"qwen3-next takes a budget", "dashscope/qwen3-next-80b-a3b-thinking",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget":2048`, false},
		{"qwen-turbo takes a budget", "dashscope/qwen-turbo",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget":2048`, false},
		{"open-weight VL takes a budget", "dashscope/qwen3-vl-30b-a3b",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget":2048`, false},
		{"large open-weight VL does too", "dashscope/qwen3-vl-235b-a22b",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget":2048`, false},
		{"non-thinking next does not get a budget", "dashscope/qwen3-next-80b-a3b-instruct",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget"`, true},
		{"the flag stays alongside the budget", "dashscope/qwen-plus",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"enable_thinking":true`, false},
		{"guest kimi-k2.6 thinks only when asked to", "dashscope/kimi-k2.6",
			llms.WithReasoning(llms.ReasoningNone, 2048), `"enable_thinking":true`, false},
		{"guest kimi-k2.5 thinks only when asked to", "dashscope/kimi-k2.5",
			llms.WithReasoning(llms.ReasoningNone, 2048), `"enable_thinking":true`, false},
		{"guest kimi-k2.7-code needs no flag", "dashscope/kimi-k2.7-code",
			llms.WithReasoning(llms.ReasoningNone, 2048), `"enable_thinking"`, true},
		{"guest glm-5.2 needs no flag", "dashscope/glm-5.2",
			llms.WithReasoning(llms.ReasoningNone, 2048), `"enable_thinking"`, true},
		{"kimi-k2.6 on Moonshot gets no DashScope flag", "moonshot/kimi-k2.6",
			llms.WithReasoning(llms.ReasoningLow, 0), `"enable_thinking"`, true},
		{"guest glm-5.2 takes a budget", "dashscope/glm-5.2",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget":2048`, false},
		{"glm-5.2 generation snapshot does too", "dashscope/glm-5.2-fast-preview",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget":2048`, false},
		{"guest glm-5.1 takes a budget", "dashscope/glm-5.1",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget":2048`, false},
		{"guest kimi takes a budget", "dashscope/kimi-k2.7-code",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget":2048`, false},
		{"guest glm-5 takes a budget", "dashscope/glm-5",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget":2048`, false},
		{"guest glm-4.7 takes a budget", "dashscope/glm-4.7",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget":2048`, false},
		{"guest glm-4.6 takes a budget", "dashscope/glm-4.6",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget":2048`, false},
		{"guest glm-4.5 takes a budget", "dashscope/glm-4.5",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget":2048`, false},
		{"guest glm-4.5-air takes a budget", "dashscope/glm-4.5-air",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget":2048`, false},
		{"guest kimi-k2.6 takes a budget", "dashscope/kimi-k2.6",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget":2048`, false},
		{"guest kimi-k2.5 takes a budget", "dashscope/kimi-k2.5",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget":2048`, false},
		{"guest kimi-k2-thinking takes a budget", "dashscope/kimi-k2-thinking",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget":2048`, false},
		{"glm-5.3 ignores a budget", "dashscope/glm-5.3",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget"`, true},
		{"glm-5.3 gets the effort instead", "dashscope/glm-5.3",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"reasoning_effort":"low"`, false},
		{"guest kimi-k3 still gets no budget", "dashscope/kimi-k3",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget"`, true},
		{"guest deepseek-v4 takes a budget", "dashscope/deepseek-v4-pro",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget":2048`, false},
		{"dated deepseek-v4 snapshot does too", "dashscope/deepseek-v4-flash-0731",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget":2048`, false},
		{"deepseek-v4.1-flash gets no budget", "dashscope/deepseek-v4.1-flash",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget"`, true},
		{"guest omits effort when a budget is set", "dashscope/glm-5.2",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"reasoning_effort"`, true},
		{"deepseek-v3.2 does not get a budget", "dashscope/deepseek-v3.2",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget"`, true},
		{"guest without a gateway name does not get a budget", "glm-5.2",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget"`, true},
		{"bare kimi does not get a budget", "kimi-k3",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget"`, true},
		{"bare deepseek-v4 does not get a budget", "deepseek-v4-pro",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget"`, true},
		{"bare qwen still matches the gateway", "qwen-plus",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget":2048`, false},
		{"glm on its own gateway does not get a budget", "zai/glm-5.2",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget"`, true},
		{"kimi on its own gateway does not get a budget", "moonshot/kimi-k3",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget"`, true},
		{"glm via openrouter does not get a budget", "openrouter/z-ai/glm-5.2",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget"`, true},
		{"deepseek on its own gateway does not get a budget", "deepseek/deepseek-v4-pro",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget"`, true},
		{"a different host does not get a budget", "vercel_ai_gateway/alibaba/qwen3.7-plus",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget"`, true},
		{"non-qwen does not get a budget", "gpt-5.2",
			llms.WithReasoning(llms.ReasoningLow, 2048), `"thinking_budget"`, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			body := bodyForCall(t, tc.model, llms.WithMaxTokens(8000), tc.opt)
			if got := strings.Contains(body, tc.want); got == tc.absent {
				verb := "does not contain"
				if tc.absent {
					verb = "contains"
				}
				t.Errorf("request body %s %s\nbody: %s", verb, tc.want, body)
			}
		})
	}
}

func TestDashScopeGuestBudgetTravelsWithTheAnswerOnlyLimit(t *testing.T) {
	t.Parallel()

	for _, model := range []string{
		"dashscope/glm-5.2", "dashscope/glm-5.1", "dashscope/glm-4.7",
		"dashscope/kimi-k2.7-code", "dashscope/kimi-k2.6",
	} {
		t.Run(model, func(t *testing.T) {
			t.Parallel()
			body := bodyForCall(t, model,
				llms.WithMaxTokens(300), llms.WithReasoning(llms.ReasoningNone, 2000))
			if !strings.Contains(body, `"thinking_budget":2000`) || !strings.Contains(body, `"max_tokens":300`) ||
				strings.Contains(body, `"max_completion_tokens"`) {
				t.Errorf("a budget above the limit must go out next to max_tokens, "+
					"not max_completion_tokens\nbody: %s", body)
			}
		})
	}
}

func TestDashScopeBudgetIsNotCappedByTheAnswerLimit(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		name  string
		model string
	}{
		{"qwen keeps the whole budget", "dashscope/qwen3-max"},
		{"glm keeps the whole budget", "dashscope/glm-5.2"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			body := bodyForCall(t, tc.model,
				llms.WithMaxTokens(2000), llms.WithReasoning(llms.ReasoningLow, 8192))
			if !strings.Contains(body, `"thinking_budget":8192`) {
				t.Errorf("a small answer limit must not shrink the thinking budget "+
					"(max_tokens limits the answer only when thinking_budget is set)\nbody: %s", body)
			}
		})
	}
}

func TestDashScopeDeepSeekBudgetLeavesRoomForTheAnswer(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"dashscope/deepseek-v4-pro", "dashscope/deepseek-v4-flash-0731"} {
		t.Run(model, func(t *testing.T) {
			t.Parallel()
			resp, sent := sendForWarningsWith(t, model, nil,
				llms.WithMaxTokens(600), llms.WithReasoning(llms.ReasoningNone, 2000))
			if sent["thinking_budget"] != float64(400) || sent["max_tokens"] != float64(600) {
				t.Errorf("max_tokens counts the thinking too, so the budget must leave answer room: %v", sent)
			}
			if w := warningFor(t, resp, "WithReasoning"); w.Kind != llms.WarningClamp || w.Sent != "400 tokens" {
				t.Errorf("reasoning warning = %+v", w)
			}
		})
	}
}

func TestAnUnservableEffortWithToolsIsRefusedBeforeTheNetwork(t *testing.T) {
	t.Parallel()

	offers := map[string]llms.CallOption{
		"typed":             llms.WithTools([]llms.Tool{weatherTool()}),
		"in the extra body": weatherToolInTheExtraBody(),
	}
	for _, model := range []string{"gpt-5.6-sol", "gpt-6-sol", "gpt-6-luna", "gpt-5.5", "gpt-5.4-nano"} {
		for offer, tools := range offers {
			t.Run(model+" with tools "+offer, func(t *testing.T) {
				t.Parallel()

				doer := &bodyDoer{}
				_, err := newUnitLLM(t, append(azureDeployment(APITypeAzure), WithModel(model), WithHTTPClient(doer))...).
					GenerateContent(context.Background(),
						[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
						tools, llms.WithReasoning(llms.ReasoningHigh, 0))

				var want *reasoning.ErrEffortWithTools
				if !errors.As(err, &want) {
					t.Fatalf("asking %s to think alongside tools %s must be refused, got err=%v", model, offer, err)
				}
				if doer.body != nil {
					t.Error("the refusal must come before the request leaves")
				}
			})
		}
	}
}

func TestAnExplicitNoThinkingWithToolsIsStillServed(t *testing.T) {
	t.Parallel()

	body := bodyForCall(t, "gpt-5.6-sol",
		llms.WithTools([]llms.Tool{weatherTool()}), llms.WithReasoningDisabled())

	if !strings.Contains(body, `"reasoning_effort":"none"`) {
		t.Errorf("a caller who asked not to think keeps being served\nbody: %s", body)
	}
}

func TestTheEffortNoneStillTurnsReasoningOffOnTheWire(t *testing.T) {
	t.Parallel()

	body := bodyForCall(t, "gpt-5.1", llms.WithReasoning(llms.ReasoningEffort("none"), 0))
	if !strings.Contains(body, `"reasoning_effort":"none"`) {
		t.Errorf("want reasoning_effort none on the wire, got %s", body)
	}
}

func TestTopLogProbsAsksForTheLogProbsTheyNeed(t *testing.T) {
	t.Parallel()

	body := bodyForCall(t, "gpt-4o", llms.WithTopLogProbs(1))
	if !strings.Contains(body, `"logprobs":true`) || !strings.Contains(body, `"top_logprobs":1`) {
		t.Errorf("OpenAI takes top_logprobs only beside logprobs true, got %s", body)
	}
}
