package openai

import (
	"cmp"
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
)

type bodyDoer struct {
	body    []byte
	path    string
	content string
}

func (d *bodyDoer) Do(req *http.Request) (*http.Response, error) {
	d.body, _ = io.ReadAll(req.Body)
	d.path = req.URL.Path
	content, _ := json.Marshal(cmp.Or(d.content, "ok"))
	answer := `{"id":"x","object":"chat.completion","created":1,"model":"m",` +
		`"choices":[{"index":0,"message":{"role":"assistant","content":` + string(content) + `},` +
		`"finish_reason":"stop"}]}`
	if strings.HasSuffix(d.path, "/responses") {
		answer = `{"id":"resp_x","object":"response","model":"m","status":"completed","output":[` +
			`{"type":"message","id":"msg_x","status":"completed","role":"assistant",` +
			`"content":[{"type":"output_text","text":` + string(content) + `,"annotations":[]}]}]}`
	}
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"application/json"}},
		Body:       io.NopCloser(strings.NewReader(answer)),
	}, nil
}

func clientDialing(t *testing.T, srv *httptest.Server) *http.Client {
	t.Helper()

	addr := srv.Listener.Addr().String()
	transport := &http.Transport{DialContext: func(ctx context.Context, network, _ string) (net.Conn, error) {
		return (&net.Dialer{}).DialContext(ctx, network, addr)
	}}
	t.Cleanup(transport.CloseIdleConnections)
	return &http.Client{Transport: transport}
}

func hostCall(t *testing.T, baseURL, model string, opts ...llms.CallOption) (map[string]any, map[string]llms.Warning) {
	t.Helper()

	doer := &bodyDoer{}
	llm := newUnitLLM(t, WithBaseURL(baseURL), WithModel(model), WithHTTPClient(doer))
	resp, err := llm.GenerateContent(context.Background(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, opts...)
	require.NoError(t, err)
	var body map[string]any
	require.NoError(t, json.Unmarshal(doer.body, &body))
	warnings := map[string]llms.Warning{}
	for _, w := range resp.Warnings {
		warnings[w.Option] = w
	}
	return body, warnings
}

func TestGLMOnZAIIsSentTheTemperatureRangeZAIDocuments(t *testing.T) {
	t.Parallel()

	for _, route := range []struct{ baseURL, model string }{
		{"https://api.z.ai/api/paas/v4", "glm-4.6"},
		{"https://open.bigmodel.cn/api/paas/v4", "glm-4.6"},
		{"http://litellm.internal/v1", "zai/glm-4.6"},
	} {
		for asked, sent := range map[float64]float64{1.5: 1, 1.0001: 1, -0.5: 0} {
			body, warnings := hostCall(t, route.baseURL, route.model, llms.WithTemperature(asked))
			assert.InDelta(t, sent, body["temperature"], 0, route)
			if assert.Contains(t, warnings, "WithTemperature", route) {
				assert.Equal(t, llms.WarningClamp, warnings["WithTemperature"].Kind)
				assert.Equal(t, strconv.FormatFloat(asked, 'g', -1, 64), warnings["WithTemperature"].Asked)
				assert.Equal(t, strconv.FormatFloat(sent, 'g', -1, 64), warnings["WithTemperature"].Sent)
			}
		}

		for _, asked := range []float64{0.7, 1} {
			body, warnings := hostCall(t, route.baseURL, route.model, llms.WithTemperature(asked))
			assert.InDelta(t, asked, body["temperature"], 1e-9, route)
			assert.NotContains(t, warnings, "WithTemperature", route)
		}
	}

	for _, route := range []struct{ baseURL, model string }{
		{"http://litellm.internal/v1", "glm-4.6"},
		{"https://ai-gateway.vercel.sh/v1", "zai/glm-4.6"},
	} {
		body, warnings := hostCall(t, route.baseURL, route.model, llms.WithTemperature(1.5))
		assert.InDelta(t, 1.5, body["temperature"], 1e-9, "another host decides its own range: %v", route)
		assert.NotContains(t, warnings, "WithTemperature", route)
	}
}

func TestGLMOnZAIIsSentTheTopPRangeZAIDocuments(t *testing.T) {
	t.Parallel()

	for _, route := range []struct{ baseURL, model string }{
		{"https://api.z.ai/api/paas/v4", "glm-4-32b-0414-128k"},
		{"https://open.bigmodel.cn/api/paas/v4", "glm-4.6"},
		{"http://litellm.internal/v1", "zai/glm-4-32b-0414-128k"},
	} {
		for asked, sent := range map[float64]float64{0: 0.01, 0.005: 0.01, 1.2: 1} {
			body, warnings := hostCall(t, route.baseURL, route.model, llms.WithTopP(asked))
			assert.InDelta(t, sent, body["top_p"], 0, route)
			if assert.Contains(t, warnings, "WithTopP", route) {
				assert.Equal(t, llms.WarningClamp, warnings["WithTopP"].Kind)
				assert.Equal(t, strconv.FormatFloat(asked, 'g', -1, 64), warnings["WithTopP"].Asked)
				assert.Equal(t, strconv.FormatFloat(sent, 'g', -1, 64), warnings["WithTopP"].Sent)
			}
		}

		for _, asked := range []float64{0.01, 0.5, 1} {
			body, warnings := hostCall(t, route.baseURL, route.model, llms.WithTopP(asked))
			assert.InDelta(t, asked, body["top_p"], 1e-9, route)
			assert.NotContains(t, warnings, "WithTopP", route)
		}
	}

	for _, route := range []struct{ baseURL, model string }{
		{"http://litellm.internal/v1", "glm-4.6"},
		{"https://ai-gateway.vercel.sh/v1", "zai/glm-4.6"},
	} {
		body, warnings := hostCall(t, route.baseURL, route.model, llms.WithTopP(0))
		assert.InDelta(t, 0, body["top_p"], 1e-9, "another host decides its own range: %v", route)
		assert.NotContains(t, warnings, "WithTopP", route)
	}
}

func TestVendorsThatRefuseTheEndsOfTheRangeAreSentTheNearestValue(t *testing.T) {
	t.Parallel()

	for _, route := range []struct {
		baseURL, model string
		temperature    float64
		options        []llms.CallOption
	}{
		{"https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "qwen3.8-max", 1.99, nil},
		{"https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "glm-5.4", 1.99, nil},
		{"https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1", "qwen3.8-flash", 1.99, nil},
		{"http://litellm.internal/v1", "dashscope/qwen4-max", 1.99, nil},
		{"https://api.x.ai/v1", "grok-4.7", 2, nil},
		{"http://litellm.internal/v1", "xai/grok-4.7", 2, nil},
		{"https://api.deepseek.com/v1", "deepseek-v4.1-flash", 2, []llms.CallOption{llms.WithReasoningDisabled()}},
	} {
		body, warnings := hostCall(t, route.baseURL, route.model,
			append(route.options, llms.WithTemperature(2), llms.WithTopP(0))...)
		assert.InDelta(t, route.temperature, body["temperature"], 0, route)
		assert.InDelta(t, 0.01, body["top_p"], 0, route)
		assert.Equal(t, llms.WarningClamp, warnings["WithTopP"].Kind, route)
		if route.temperature < 2 {
			assert.Equal(t, llms.WarningClamp, warnings["WithTemperature"].Kind, route)
		} else {
			assert.NotContains(t, warnings, "WithTemperature", route)
		}

		body, warnings = hostCall(t, route.baseURL, route.model,
			append(route.options, llms.WithTemperature(1.9), llms.WithTopP(0.001))...)
		assert.InDelta(t, 1.9, body["temperature"], 0, route)
		assert.InDelta(t, 0.001, body["top_p"], 0, route)
		assert.NotContains(t, warnings, "WithTemperature", route)
		assert.NotContains(t, warnings, "WithTopP", route)
	}

	body, warnings := hostCall(t, "http://vllm.internal/v1", "qwen3.8-max", llms.WithTemperature(2), llms.WithTopP(0))
	assert.InDelta(t, 2, body["temperature"], 0)
	assert.InDelta(t, 0, body["top_p"], 0)
	assert.Empty(t, warnings)

	_, warnings = hostCall(t, "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "kimi-k3", llms.WithTemperature(2))
	assert.Equal(t, "2", warnings["WithTemperature"].Asked, "a pinned model reports the value the caller gave")
}

func TestAFixedTemperatureIsReportedAgainstTheOneTheModelRunsAt(t *testing.T) {
	t.Parallel()

	for _, route := range []struct{ baseURL, model string }{
		{"https://api.moonshot.ai/v1", "kimi-k2.6"}, {"http://litellm.internal/v1", "moonshot/kimi-k2.6"},
	} {
		for _, tc := range []struct {
			options []llms.CallOption
			runsAt  float64
			other   float64
		}{
			{nil, 1, 0.6},
			{[]llms.CallOption{llms.WithReasoningDisabled()}, 0.6, 1},
		} {
			body, warnings := hostCall(t, route.baseURL, route.model, append(tc.options, llms.WithTemperature(tc.runsAt))...)
			assert.NotContains(t, body, "temperature", route)
			assert.NotContains(t, warnings, "WithTemperature", "%v runs at %v", route, tc.runsAt)

			_, warnings = hostCall(t, route.baseURL, route.model, append(tc.options, llms.WithTemperature(tc.other))...)
			assert.Equal(t, llms.WarningDrop, warnings["WithTemperature"].Kind, "%v does not run at %v", route, tc.other)
		}
	}
}

func TestMistralIsSentTheSamplingRangeItsSchemaNames(t *testing.T) {
	t.Parallel()

	for _, route := range []struct{ baseURL, model string }{
		{"https://api.mistral.ai/v1", "mistral-small-latest"},
		{"http://litellm.internal/v1", "mistral/mistral-small-latest"},
		{"http://litellm.internal/mistral/v1", "mistral-small-latest"},
		{"http://vllm.internal/v1", "mistral-small-latest"},
		{"https://api.mistral.ai/v1", "ft:open-mistral-7b:org:20261012"},
	} {
		for _, tc := range []struct {
			option      llms.CallOption
			field, name string
			asked, sent float64
		}{
			{llms.WithTemperature(2), "temperature", "WithTemperature", 2, 1.5},
			{llms.WithTemperature(1.6), "temperature", "WithTemperature", 1.6, 1.5},
			{llms.WithTemperature(-0.5), "temperature", "WithTemperature", -0.5, 0},
			{llms.WithTopP(0), "top_p", "WithTopP", 0, 0.01},
			{llms.WithTopP(1.2), "top_p", "WithTopP", 1.2, 1},
		} {
			body, warnings := hostCall(t, route.baseURL, route.model, tc.option)
			assert.InDelta(t, tc.sent, body[tc.field], 1e-9, route)
			if assert.Contains(t, warnings, tc.name, route) {
				assert.Equal(t, llms.WarningClamp, warnings[tc.name].Kind)
				assert.Equal(t, strconv.FormatFloat(tc.asked, 'g', -1, 64), warnings[tc.name].Asked)
				assert.Equal(t, strconv.FormatFloat(tc.sent, 'g', -1, 64), warnings[tc.name].Sent)
			}
		}

		body, warnings := hostCall(t, route.baseURL, route.model, llms.WithTemperature(1.5), llms.WithTopP(0.5))
		assert.InDelta(t, 1.5, body["temperature"], 1e-9, route)
		assert.InDelta(t, 0.5, body["top_p"], 1e-9, route)
		assert.NotContains(t, warnings, "WithTemperature", route)
		assert.NotContains(t, warnings, "WithTopP", route)
	}

	for _, route := range []struct{ baseURL, model string }{
		{"https://openrouter.ai/api/v1", "mistralai/mistral-small"},
		{"https://openrouter.ai/api/v1", "mistral-small-latest"},
		{"http://vllm.internal/v1", "llama-3.3-70b-instruct"},
	} {
		body, warnings := hostCall(t, route.baseURL, route.model, llms.WithTemperature(2), llms.WithTopP(0))
		assert.InDelta(t, 2, body["temperature"], 1e-9, "another host decides its own range: %v", route)
		assert.InDelta(t, 0, body["top_p"], 1e-9, "another host decides its own range: %v", route)
		assert.NotContains(t, warnings, "WithTemperature", route)
		assert.NotContains(t, warnings, "WithTopP", route)
	}
}

func TestZAIAndMistralAreSentTheAnswerLimitTheirSchemasName(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct{ baseURL, model string }{
		{"https://api.z.ai/api/paas/v4", "glm-4.6"},
		{"https://open.bigmodel.cn/api/paas/v4", "glm-5.2"},
		{"https://api.mistral.ai/v1", "mistral-large-latest"},
		{"https://codestral.mistral.ai/v1", "codestral-latest"},
		{"http://litellm.internal/v1", "zai/glm-5.2"},
		{"http://litellm.internal/v1", "mistral/mistral-large-latest"},
	} {
		body, _ := hostCall(t, tc.baseURL, tc.model, llms.WithMaxTokens(1000))
		assert.InDelta(t, 1000, body["max_tokens"], 0, tc.model)
		assert.NotContains(t, body, "max_completion_tokens", tc.model)
	}

	for _, tc := range []struct{ baseURL, model string }{
		{"http://litellm.internal/v1", "glm-5.2"},
		{"https://ai-gateway.vercel.sh/v1", "zai/glm-5.2"},
	} {
		body, _ := hostCall(t, tc.baseURL, tc.model, llms.WithMaxTokens(1000))
		assert.InDelta(t, 1000, body["max_completion_tokens"], 0, tc.model)
		assert.NotContains(t, body, "max_tokens", tc.model)
	}
}

func TestZAIIsSentNoToolsWhenAskedNotToCallThem(t *testing.T) {
	t.Parallel()

	tools := llms.WithTools([]llms.Tool{astraTool()})
	lookup := map[string]any{"type": "function", "function": map[string]any{"name": "lookup"}}
	for _, route := range []struct{ baseURL, model string }{
		{"https://api.z.ai/api/paas/v4", "glm-4.6"},
		{"https://open.bigmodel.cn/api/paas/v4", "glm-4.6"},
		{"http://litellm.internal/v1", "zai/glm-4.6"},
	} {
		for name, opts := range map[string][]llms.CallOption{
			"by name":     {tools, llms.WithToolChoice("none")},
			"as a struct": {tools, llms.WithToolChoice(llms.ToolChoice{Type: "none"})},
			"in the extra body": {tools,
				llms.WithExtraBody(map[string]any{"tool_choice": "none", "do_sample": true})},
			"with the tools in the extra body": {
				llms.WithExtraBody(map[string]any{"tools": []any{lookup}, "do_sample": true}), llms.WithToolChoice("none")},
			"with both in the extra body": {tools,
				llms.WithExtraBody(map[string]any{"tools": []any{lookup}, "tool_choice": "none", "do_sample": true})},
		} {
			body, warnings := hostCall(t, route.baseURL, route.model, opts...)
			assert.NotContains(t, body, "tools", "%s %s", route.model, name)
			assert.NotContains(t, body, "tool_choice", "%s %s", route.model, name)
			assert.Equal(t, llms.Warning{
				Kind: llms.WarningSubstitute, Option: "WithToolChoice", Model: route.model, Asked: "none", Sent: "no tools",
				Reason: "Z.ai takes only tool_choice auto, so the tools stay off the request",
			}, warnings["WithToolChoice"], "%s %s", route.model, name)
			if name != "by name" && name != "as a struct" {
				assert.Equal(t, true, body["do_sample"], "the rest of the extra body still goes: %s %s", route.model, name)
			}
		}
	}

	extra := map[string]any{"tool_choice": "none"}
	hostCall(t, "https://api.z.ai/api/paas/v4", "glm-4.6", tools, llms.WithExtraBody(extra))
	assert.Equal(t, map[string]any{"tool_choice": "none"}, extra, "the caller's extra body stays as it was")

	for _, route := range []struct{ baseURL, model string }{
		{"http://vllm.internal:8000/v1", "glm-4.6"},
		{"https://ai-gateway.vercel.sh/v1", "zai/glm-4.6"},
	} {
		body, warnings := hostCall(t, route.baseURL, route.model, tools, llms.WithToolChoice("none"))
		assert.Equal(t, "none", body["tool_choice"], route.model)
		assert.Len(t, body["tools"], 1, route.model)
		assert.NotContains(t, warnings, "WithToolChoice", route.model)
	}

	body, warnings := hostCall(t, "https://api.z.ai/api/paas/v4", "glm-4.6", tools, llms.WithToolChoice("auto"))
	assert.Equal(t, "auto", body["tool_choice"])
	assert.Len(t, body["tools"], 1)
	assert.NotContains(t, warnings, "WithToolChoice")
}
