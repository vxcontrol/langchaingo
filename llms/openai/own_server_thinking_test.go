package openai

import (
	"bytes"
	"cmp"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

func TestOpenWeightsOnAServerOfOnesOwnTakeThinkingThroughTheirTemplate(t *testing.T) {
	t.Parallel()

	const vllm = "http://vllm.internal:8000/v1"
	type levels = map[llms.ReasoningEffort]string
	for _, tc := range []struct {
		baseURL, model, argument string
		sent                     levels
	}{
		{vllm, "Qwen/Qwen4-35B-A3B-FP8", "enable_thinking", levels{"minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh"}},
		{vllm, "Qwen/Qwen3.8-27B-FP8", "enable_thinking", levels{"minimal": "low", "low": "low", "medium": "medium", "high": "xhigh", "xhigh": "xhigh", "max": "xhigh"}},
		{vllm, "zai-org/GLM-5.2-FP8", "enable_thinking", levels{"minimal": "high", "low": "high", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}},
		{vllm, "deepseek-ai/DeepSeek-V4.1-Flash", "enable_thinking", levels{"minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}},
		{vllm, "deepseek-ai/DeepSeek-V4-Pro", "thinking", levels{"low": "low", "high": "high", "max": "max"}},
		{vllm, "Qwen/Qwen3.5-27B", "enable_thinking", levels{"low": "", "high": ""}},
		{vllm, "google/gemma-4-31B-it", "enable_thinking", levels{"high": ""}},
		{vllm, "moonshotai/Kimi-K2.6", "thinking", levels{"high": ""}},
		{gatewayBaseURL, "hosted_vllm/Qwen/Qwen3.8-27B", "enable_thinking", levels{"high": "xhigh"}},
	} {
		body, _ := hostCall(t, tc.baseURL, tc.model)
		assert.NotContains(t, body, "chat_template_kwargs", "%s: thinking unset", tc.model)

		body, warnings := hostCall(t, tc.baseURL, tc.model, llms.WithReasoningDisabled())
		assert.Equal(t, map[string]any{tc.argument: false}, body["chat_template_kwargs"], "%s: off", tc.model)
		assert.NotContains(t, body, "reasoning_effort", "%s: off", tc.model)
		assert.Empty(t, warnings, "%s: off", tc.model)

		for asked, sent := range tc.sent {
			body, warnings := hostCall(t, tc.baseURL, tc.model, llms.WithReasoning(asked, 0))
			assert.Equal(t, map[string]any{tc.argument: true}, body["chat_template_kwargs"], "%s: %s", tc.model, asked)
			if sent == "" {
				assert.NotContains(t, body, "reasoning_effort", "%s: %s", tc.model, asked)
			} else {
				assert.Equal(t, sent, body["reasoning_effort"], "%s: %s", tc.model, asked)
			}
			assert.Equal(t, sent != string(asked), warnings["WithReasoning"].Kind != "", "%s: %s", tc.model, asked)
		}
	}
}

func TestAVLLMPrefixOfLiteLLMReadsTheTemplateOfTheWeightsItNames(t *testing.T) {
	t.Parallel()

	asks := map[string][]llms.CallOption{
		"unset": nil, "off": {llms.WithReasoningDisabled()},
		"high":  {llms.WithReasoning(llms.ReasoningHigh, 0)},
		"tools": {lookupTool, llms.WithToolChoice("required"), llms.WithReasoning(llms.ReasoningLow, 0), llms.WithTemperature(0.7)},
	}
	for weights, names := range map[string][]string{
		"Qwen/Qwen3.6-27B-FP8":          {"vllm/qwen3.6-27b-fp8", "hosted_vllm/qwen3.6-27b-fp8", "vllm/Qwen/Qwen3.6-27B-FP8"},
		"Qwen/Qwen3.8-27B":              {"vllm/qwen3.8-27b", "hosted_vllm/Qwen/Qwen3.8-27B"},
		"Qwen/Qwen4-35B-A3B":            {"vllm/qwen4-35b-a3b"},
		"zai-org/GLM-5.2":               {"vllm/glm-5.2"},
		"deepseek-ai/DeepSeek-V4-Flash": {"vllm/deepseek-v4-flash"},
		"moonshotai/Kimi-K2.6":          {"hosted_vllm/kimi-k2.6"},
		"google/gemma-4-31B-it":         {"vllm/gemma-4-31b-it"},
	} {
		for ask, options := range asks {
			want, wantWarnings := hostCall(t, gatewayBaseURL, weights, options...)
			delete(want, "model")
			for _, name := range names {
				got, warnings := hostCall(t, gatewayBaseURL, name, options...)
				assert.Equal(t, name, got["model"])
				delete(got, "model")
				assert.Equal(t, want, got, "%s: %s", name, ask)
				assert.Len(t, warnings, len(wantWarnings), "%s: %s", name, ask)
			}
		}
	}
}

func TestAReleaseNobodyListedTakesTheTemplateOfItsLine(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct{ baseURL, model, argument string }{
		{"http://vllm.internal:8000/v1", "Qwen/Qwen4.1-35B-A3B-FP8", "enable_thinking"},
		{"http://vllm.internal:8000/v1", "deepseek-ai/DeepSeek-V4.2-Flash-FP8", "enable_thinking"},
		{"http://vllm.internal:8000/v1", "deepseek-ai/DeepSeek-V5", "enable_thinking"},
		{"http://vllm.internal:8000/v1", "google/gemma-5-27b-it", "enable_thinking"},
		{"http://vllm.internal:8000/v1", "moonshotai/Kimi-K2.9", "thinking"},
		{"http://vllm.internal:8000/v1", "zai-org/GLM-5.5", "enable_thinking"},
		{"http://vllm.internal:8000/v1", "moonshotai/Kimi-K4", "thinking"},
		{gatewayBaseURL, "hosted_vllm/zai-org/GLM-5.5", "enable_thinking"},
		{gatewayBaseURL, "vllm/glm-5.5", "enable_thinking"},
		{gatewayBaseURL, "vllm/kimi-k4", "thinking"},
	} {
		body, warnings := hostCall(t, tc.baseURL, tc.model, llms.WithReasoningDisabled())
		assert.Equal(t, map[string]any{tc.argument: false}, body["chat_template_kwargs"], tc.model)
		assert.NotContains(t, body, "thinking", tc.model)
		assert.NotContains(t, body, "reasoning_effort", tc.model)
		assert.Equal(t, llms.WarningInherit, warnings["WithModel"].Kind, tc.model)
	}
}

func TestAnOffForWeightsThatAlwaysThinkGoesOutWithoutASwitchToTheCallersServer(t *testing.T) {
	t.Parallel()

	for _, route := range []struct{ baseURL, model string }{
		{"http://vllm.internal:8000/v1", "Qwen/Qwen3.8-2.4T-A95B"},
		{"http://vllm.internal:8000/v1", "zai-org/GLM-5.3"},
		{"http://vllm.internal:8000/v1", "moonshotai/Kimi-K3"},
		{"http://vllm.internal:8000/v1", "mistralai/Mistral-Large-4-1T-A52B"},
		{"http://vllm.internal:8000/v1", "deepseek-ai/DeepSeek-R1"},
		{"http://vllm.internal:8000/v1", "openai/gpt-oss-120b"},
		{"http://localhost:11434/v1", "deepseek-r1:32b"},
		{"http://localhost:11434/v1", "gpt-oss:20b"},
		{"http://localhost:11434/v1", "mistral-5-nano"},
		{"http://localhost:11434/v1", "minimax-m3.1-flash"},
		{gatewayBaseURL, "hosted_vllm/Qwen/QwQ-32B"},
		{gatewayBaseURL, "qwen3.8-2.4t-a95b"},
		{gatewayBaseURL, "deepseek-reasoner"},
		{gatewayBaseURL, "kimi-k3"},
		{gatewayBaseURL, "kimi-k2-thinking"},
		{gatewayBaseURL, "zai-glm-5-3"},
		{gatewayBaseURL, "mistral-large-latest"},
	} {
		body, warnings := hostCall(t, route.baseURL, route.model, llms.WithReasoningDisabled())
		for _, field := range []string{"reasoning_effort", "thinking", "enable_thinking", "chat_template_kwargs"} {
			assert.NotContains(t, body, field, "%v", route)
		}
		assert.Equal(t, llms.WarningDrop, warnings["WithReasoningDisabled"].Kind, "%v", route)
	}

	body, _ := hostCall(t, "http://vllm.internal:8000/v1", "Qwen/Qwen3.8-2.4T-A95B", llms.WithReasoning(llms.ReasoningHigh, 0))
	assert.Equal(t, "xhigh", body["reasoning_effort"])
	assert.NotContains(t, body, "chat_template_kwargs")
}

func TestAnOffForAModelThatAlwaysThinksIsRefusedWhereItsVendorAnswers(t *testing.T) {
	t.Parallel()

	for _, route := range []struct{ baseURL, model string }{
		{"http://api.moonshot.ai/v1", "kimi-k3"},
		{gatewayBaseURL, "moonshot/kimi-k3"},
		{gatewayBaseURL, "moonshot/kimi-k2-thinking"},
		{gatewayBaseURL, "moonshot/kimi-k2.7-code-highspeed"},
		{gatewayBaseURL, "dashscope/qwen3-next-80b-a3b-thinking"},
		{gatewayBaseURL, "mistral/zai-glm-5-3"},
		{gatewayBaseURL, "zai/glm-5.3"},
		{gatewayBaseURL, "deepseek/deepseek-reasoner"},
		{gatewayBaseURL, "claude-opus-5-5"},
		{gatewayBaseURL, "gpt-6.3-astra"},
		{gatewayBaseURL, "grok-4.7"},
		{"https://api.groq.com/openai/v1", "openai/gpt-oss-120b"},
		{"https://generativelanguage.googleapis.com/v1beta/openai", "gemini-3.8-flash"},
	} {
		body, _, err := callRecording(t, route.baseURL, route.model, llms.WithReasoningDisabled())
		require.ErrorAs(t, err, new(*reasoning.ErrReasoningOffUnsupported), "%v", route)
		assert.Nil(t, body, "%v", route)
	}
}

func TestAGatewayTurnsAGeminiThatAlwaysThinksDownToItsLowestLevel(t *testing.T) {
	t.Parallel()

	for _, model := range []string{
		"gemini-3.8-flash", "gemini-2.5-pro", "gemini/gemini-3.1-pro-preview", "vertex_ai/gemini-4-carbon",
	} {
		body, warnings := hostCall(t, gatewayBaseURL, model, llms.WithReasoningDisabled())
		assert.Equal(t, "none", body["reasoning_effort"], model)
		assert.Equal(t, llms.WarningSubstitute, warnings["WithReasoningDisabled"].Kind, model)
	}
}

func TestOllamasMistralLargeIsNotTheReleaseThatThinks(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"mistral-large", "mistral-large:123b"} {
		body, warnings := hostCall(t, "http://localhost:11434/v1", model, llms.WithReasoningDisabled())
		assert.NotContains(t, body, "reasoning_effort", model)
		assert.NotContains(t, warnings["WithReasoningDisabled"].Reason, "always thinks", model)
	}
}

func TestAnOffForAModelTheTablesDoNotKnowSaysThatNothingWasSent(t *testing.T) {
	t.Parallel()

	for _, route := range []struct{ baseURL, model string }{
		{azureV1, "my-deployment"},
		{"https://api.together.xyz/v1", "acme/new-thinker-9b"},
		{"https://api.openai.com/v1", "gpt-daybreak-blue-6-sol"},
	} {
		body, warnings := hostCall(t, route.baseURL, route.model, llms.WithReasoningDisabled())
		for _, field := range []string{"reasoning_effort", "thinking", "enable_thinking", "chat_template_kwargs"} {
			assert.NotContains(t, body, field, route.model)
		}
		assert.Equal(t, llms.WarningDrop, warnings["WithReasoningDisabled"].Kind, route.model)
		assert.NotContains(t, warnings["WithReasoningDisabled"].Reason, "always thinks", route.model)
	}
	for _, model := range []string{"gpt-4.1", "gpt-4o-mini", "gpt-5-chat-latest", "gpt-3.5-turbo"} {
		_, warnings := hostCall(t, "https://api.openai.com/v1", model, llms.WithReasoningDisabled())
		assert.Empty(t, warnings, "%s does not think", model)
	}
}

func TestAnOffReachesAServerOfOnesOwnUnderAnyName(t *testing.T) {
	t.Parallel()

	const ollama, vllm, disabled = "http://localhost:11434/v1", "http://vllm.internal:8000/v1", "disabled"
	template := func(argument string) map[string]any { return map[string]any{argument: false} }
	m3 := map[string]any{"thinking_mode": disabled}
	for _, tc := range []struct {
		baseURL, model string
		want           map[string]any
	}{
		{ollama, "my-qwen-finetune", map[string]any{"reasoning_effort": "none"}},
		{ollama, "lfm3:1.7b", map[string]any{"reasoning_effort": "none"}},
		{ollama, "acme/assistant-7b", map[string]any{"reasoning_effort": "none"}},
		{ollama, "qwen3:8b", map[string]any{"reasoning_effort": "none", "chat_template_kwargs": template("enable_thinking")}},
		{ollama, "qwen3.5:4b", map[string]any{"reasoning_effort": "none", "chat_template_kwargs": template("enable_thinking")}},
		{ollama, "deepseek-v4-flash:latest", map[string]any{"reasoning_effort": "none", "chat_template_kwargs": template("thinking")}},
		{ollama, "magistral:24b", map[string]any{"reasoning_effort": "none"}},
		{ollama, "magistral", map[string]any{"reasoning_effort": "none"}},
		{ollama, "glm-4.7-flash", map[string]any{"reasoning_effort": "none", "chat_template_kwargs": template("enable_thinking")}},
		{"http://key:11434@litellm.internal:4000/v1", "glm-5.1", map[string]any{"thinking": map[string]any{"type": disabled}, "chat_template_kwargs": template("enable_thinking")}},
		{gatewayBaseURL, "ollama_chat/magistral", map[string]any{"reasoning_effort": "none"}},
		{gatewayBaseURL, "magistral-small-latest", map[string]any{}},
		{ollama, "minimax-m3:latest", map[string]any{"reasoning_effort": "none", "chat_template_kwargs": m3}},
		{vllm, "MiniMaxAI/MiniMax-M3", map[string]any{"chat_template_kwargs": m3}},
		{gatewayBaseURL, "minimax-m3", map[string]any{"thinking": map[string]any{"type": disabled}, "chat_template_kwargs": m3}},
		{vllm, "unsloth/Qwen3-32B", map[string]any{"reasoning_effort": "none", "chat_template_kwargs": template("enable_thinking")}},
		{vllm, "RedHatAI/Qwen3.6-27B-FP8-dynamic", map[string]any{"reasoning_effort": "none", "chat_template_kwargs": template("enable_thinking")}},
		{gatewayBaseURL, "acme/Qwen3.6-35B-A3B", map[string]any{"reasoning_effort": "none", "chat_template_kwargs": template("enable_thinking")}},
		{gatewayBaseURL, "acme/GLM-5.5", map[string]any{"thinking": map[string]any{"type": disabled}, "chat_template_kwargs": template("enable_thinking")}},
		{gatewayBaseURL, "DeepSeek-V4.1-Flash", map[string]any{"thinking": map[string]any{"type": disabled}, "chat_template_kwargs": template("enable_thinking")}},
		{gatewayBaseURL, "deepseek-v4-flash", map[string]any{"thinking": map[string]any{"type": disabled}, "chat_template_kwargs": template("thinking")}},
		{gatewayBaseURL, "glm-5.1", map[string]any{"thinking": map[string]any{"type": disabled}, "chat_template_kwargs": template("enable_thinking")}},
		{gatewayBaseURL, "kimi-k2.6", map[string]any{"thinking": map[string]any{"type": disabled}, "chat_template_kwargs": template("thinking")}},
		{gatewayBaseURL, "qwen3.6-27b", map[string]any{"enable_thinking": false, "chat_template_kwargs": template("enable_thinking")}},
		{gatewayBaseURL, "qwen3.6-plus", map[string]any{"enable_thinking": false}},
		{gatewayBaseURL, "qwen3.8-27b", map[string]any{"reasoning_effort": "none"}},
		{gatewayBaseURL, "deepseek/deepseek-v4-flash", map[string]any{"thinking": map[string]any{"type": disabled}}},
		{gatewayBaseURL, "minimax/MiniMax-M3", map[string]any{"thinking": map[string]any{"type": disabled}}},
		{gatewayBaseURL, "zai/glm-5.1", map[string]any{"thinking": map[string]any{"type": disabled}}},
		{gatewayBaseURL, "dashscope/qwen3.6-27b", map[string]any{"enable_thinking": false}},
		{gatewayBaseURL, "openrouter/qwen/qwen3.6-27b", map[string]any{"reasoning_effort": "none"}},
		{"https://api.deepseek.com", "deepseek-v4-flash", map[string]any{"thinking": map[string]any{"type": disabled}}},
	} {
		body, warnings := hostCall(t, tc.baseURL, tc.model, llms.WithReasoningDisabled())
		got := map[string]any{}
		for _, field := range []string{"reasoning_effort", "thinking", "enable_thinking", "chat_template_kwargs"} {
			if value, sent := body[field]; sent {
				got[field] = value
			}
		}
		assert.Equal(t, tc.want, got, "%s on %s", tc.model, tc.baseURL)
		assert.NotEqual(t, llms.WarningDrop, warnings["WithReasoningDisabled"].Kind, "%s on %s", tc.model, tc.baseURL)
	}
}

type choosyServer struct {
	bodies  []string
	refuses map[string]string
	status  int
}

const (
	litellmRefusesThinking = "litellm.UnsupportedParamsError: openai does not support parameters: ['thinking'], for model=DeepSeek-V4.1-Flash. " +
		"To drop these, set `litellm.drop_params=True`"
	litellmRefusesEffort = "litellm.UnsupportedParamsError: openai does not support parameters: ['reasoning_effort'], for model=x"
	vllmRefusesEffort    = "[{'type': 'literal_error', 'loc': ('body', 'reasoning_effort'), 'msg': \"Input should be 'low', 'medium' or 'high'\"}]"
)

func (s *choosyServer) Do(req *http.Request) (*http.Response, error) {
	body, _ := io.ReadAll(req.Body)
	s.bodies = append(s.bodies, string(body))
	for field, refusal := range s.refuses {
		if strings.Contains(string(body), `"`+field+`":`) {
			said, _ := json.Marshal(map[string]any{"error": map[string]any{"message": refusal, "type": "invalid_request_error"}})
			return &http.Response{StatusCode: cmp.Or(s.status, http.StatusBadRequest), Header: http.Header{}, Body: io.NopCloser(bytes.NewReader(said))}, nil
		}
	}
	return (&bodyDoer{}).Do(req)
}

func TestAFieldOfOffTheServerRefusesIsLeftOutOnce(t *testing.T) {
	t.Parallel()

	ask := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}
	const inTemplate, effort, vendors = `"chat_template_kwargs":{"enable_thinking":false}`, `"reasoning_effort":"none"`, `"thinking":{"type":"disabled"}`
	for name, tc := range map[string]struct {
		model    string
		refuses  map[string]string
		attempts int
		sent     []string
		isTold   bool
	}{
		"LiteLLM before a vLLM of DeepSeek": {
			"DeepSeek-V4.1-Flash", map[string]string{"thinking": litellmRefusesThinking}, 2, []string{inTemplate, effort}, false,
		},
		"and no effort either": {
			"DeepSeek-V4.1-Flash", map[string]string{"thinking": litellmRefusesThinking, "reasoning_effort": vllmRefusesEffort}, 3, []string{inTemplate}, false,
		},
		"weights whose vendor takes the effort none, on a server that does not": {
			"qwen3.8-27b", map[string]string{"reasoning_effort": litellmRefusesEffort}, 2, []string{inTemplate}, false,
		},
		"weights nobody listed, no effort none": {
			"my-model", map[string]string{"reasoning_effort": litellmRefusesEffort}, 2, nil, true,
		},
		"a gateway before a vendor that takes no field it does not know": {
			"glm-5.1", map[string]string{"chat_template_kwargs": "property 'chat_template_kwargs' is unsupported"}, 2, []string{vendors}, false,
		},
		"weights by the name of their maker, behind a proxy that takes no argument of a template": {
			"Qwen/Qwen3.6-27B-FP8", map[string]string{"chat_template_kwargs": "property 'chat_template_kwargs' is unsupported"}, 2, []string{effort}, false,
		},
		"an Ollama that takes levels of gpt-oss alone, and reads no argument of a template": {
			"qwen3.5:4b", map[string]string{"reasoning_effort": `think value "none" is not supported for this model`}, 2, []string{inTemplate}, true,
		},
		"a quantizer's weights on an older vLLM": {
			"RedHatAI/Qwen3.6-27B-FP8-dynamic", map[string]string{"reasoning_effort": vllmRefusesEffort}, 2, []string{inTemplate}, false,
		},
	} {
		server := &choosyServer{refuses: tc.refuses}
		llm := newUnitLLM(t, WithBaseURL(gatewayBaseURL), WithModel(tc.model), WithHTTPClient(server))
		for call := range 2 {
			resp, err := llm.GenerateContent(t.Context(), ask, llms.WithReasoningDisabled())
			require.NoError(t, err, name)
			require.Len(t, server.bodies, tc.attempts+call, "%s: the refusal is met once", name)
			last := server.bodies[len(server.bodies)-1]
			for _, field := range tc.sent {
				assert.Contains(t, last, field, name)
			}
			for field := range tc.refuses {
				assert.NotContains(t, last, `"`+field+`":`, name)
			}
			assert.Equal(t, tc.isTold, len(resp.Warnings) > 0 && resp.Warnings[0].Option == "WithReasoningDisabled", name)
		}
	}
}

func TestCallsRefusedAtTheSameTimeAreAllAskedAgain(t *testing.T) {
	t.Parallel()

	const calls = 8
	refusal, _ := json.Marshal(map[string]any{"error": map[string]any{"message": litellmRefusesThinking}})
	var refused sync.WaitGroup
	refused.Add(calls)
	llm := newUnitLLM(t, WithBaseURL(gatewayBaseURL), WithModel("DeepSeek-V4.1-Flash"), WithHTTPClient(answering(func(req *http.Request) (*http.Response, error) {
		body, _ := io.ReadAll(req.Body)
		if !strings.Contains(string(body), `"thinking":`) {
			return (&bodyDoer{}).Do(req)
		}
		refused.Done()
		refused.Wait()
		return &http.Response{StatusCode: http.StatusBadRequest, Header: http.Header{}, Body: io.NopCloser(bytes.NewReader(refusal))}, nil
	})))

	errs := make(chan error, calls)
	for range calls {
		go func() {
			_, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, llms.WithReasoningDisabled())
			errs <- err
		}()
	}
	for range calls {
		assert.NoError(t, <-errs)
	}
}

func TestOnlyTheFieldARefusalNamesIsLeftOut(t *testing.T) {
	t.Parallel()

	const named = "Extra inputs are not permitted, field: 'chat_template_kwargs', value: {'enable_thinking': False}"
	off := llms.WithReasoningDisabled()
	for name, tc := range map[string]struct {
		model   string
		options []llms.CallOption
		sent    string
		unsent  string
	}{
		"the argument of the template printed": {"qwen3.6-27b", []llms.CallOption{off}, `"enable_thinking":false`, "reasoning_effort"},
		"a field of the caller beside it": {
			"glm-5.1", []llms.CallOption{off, llms.WithExtraBody(map[string]any{"reasoning_effort": "none"})}, `"thinking":{"type":"disabled"}`, "chat_template_kwargs",
		},
	} {
		server := &choosyServer{refuses: map[string]string{"chat_template_kwargs": named}}
		_, err := newUnitLLM(t, WithBaseURL(gatewayBaseURL), WithModel(tc.model), WithHTTPClient(server)).GenerateContent(
			t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, tc.options...)
		require.NoError(t, err, name)
		require.Len(t, server.bodies, 2, name)
		assert.Contains(t, server.bodies[1], tc.sent, name)
		assert.NotContains(t, server.bodies[1], tc.unsent, name)
	}
}

func TestACallThatFailsTakesNothingFromAnotherOne(t *testing.T) {
	t.Parallel()

	answer := func(status int, said string) (*http.Response, error) {
		body, _ := json.Marshal(map[string]any{"error": map[string]any{"message": said}})
		return &http.Response{StatusCode: status, Header: http.Header{}, Body: io.NopCloser(bytes.NewReader(body))}, nil
	}
	var llm *LLM
	ask := func(text string) error {
		_, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, text)}, llms.WithReasoningDisabled())
		return err
	}
	llm = newUnitLLM(t, WithBaseURL(gatewayBaseURL), WithModel("DeepSeek-V4.1-Flash"), WithHTTPClient(answering(func(req *http.Request) (*http.Response, error) {
		body, _ := io.ReadAll(req.Body)
		switch said := string(body); {
		case strings.Contains(said, `"thinking":`):
			return answer(http.StatusBadRequest, litellmRefusesThinking)
		case strings.Contains(said, "overloaded"):
			return answer(http.StatusTooManyRequests, "try later")
		case strings.Contains(said, `"reasoning_effort":`):
			assert.Error(t, ask("overloaded"))
			return answer(http.StatusBadRequest, litellmRefusesEffort)
		}
		return (&bodyDoer{}).Do(req)
	})))
	assert.NoError(t, ask("hi"))
}

func TestAServerThatRefusesWhateverItGetsIsNotAskedForever(t *testing.T) {
	t.Parallel()

	const besideTools = "Function tools with reasoning_effort are not supported for gpt-6-sol in /v1/chat/completions."
	off, high := llms.WithReasoningDisabled(), llms.WithReasoning(llms.ReasoningHigh, 0)
	for name, tc := range map[string]struct {
		model    string
		refuses  map[string]string
		options  []llms.CallOption
		attempts int
	}{
		"every field of an Off": {
			"DeepSeek-V4.1-Flash", map[string]string{"messages": litellmRefusesThinking + litellmRefusesEffort + "chat_template_kwargs"}, []llms.CallOption{off}, 3,
		},
		"an Off beside tools, and the request without it": {
			"my-deployment", map[string]string{"reasoning_effort": "Unsupported value: 'reasoning_effort' does not support 'none' with this model.", "messages": besideTools},
			[]llms.CallOption{off, lookupTool}, 2,
		},
		"a level the tables do not send, beside tools": {"gpt-4o", map[string]string{"messages": besideTools}, []llms.CallOption{high, lookupTool}, 2},
	} {
		server := &choosyServer{refuses: tc.refuses}
		llm := newUnitLLM(t, WithBaseURL(gatewayBaseURL), WithModel(tc.model), WithHTTPClient(server))
		for call := range 2 {
			_, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, tc.options...)
			var refusal *llms.APIError
			require.ErrorAs(t, err, &refusal, name)
			assert.Len(t, server.bodies, tc.attempts*(call+1), name)
		}
	}
}

func TestARefusalIsRememberedOnlyWhenTheRequestPassesWithoutTheField(t *testing.T) {
	t.Parallel()

	server := &choosyServer{refuses: map[string]string{
		"top_logprobs": `[{'type': 'value_error', 'loc': ('body',), 'msg': 'Value error', 'input': {'model': 'my-model', 'reasoning_effort': 'none', 'top_logprobs': 50}}]`,
	}}
	llm := newUnitLLM(t, WithBaseURL(gatewayBaseURL), WithModel("my-model"), WithHTTPClient(server))
	ask := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}
	_, err := llm.GenerateContent(t.Context(), ask, llms.WithReasoningDisabled(), llms.WithExtraBody(map[string]any{"top_logprobs": 50}))
	require.Error(t, err)

	resp, err := llm.GenerateContent(t.Context(), ask, llms.WithReasoningDisabled())
	require.NoError(t, err)
	assert.Empty(t, resp.Warnings)
	assert.Contains(t, server.bodies[len(server.bodies)-1], `"reasoning_effort":"none"`)
}

func TestAnUnknownFieldIsToldFromARefusalThatSpeaksOfThinking(t *testing.T) {
	t.Parallel()

	for said, isUnknown := range map[string]bool{
		litellmRefusesThinking: true,
		"litellm.UnsupportedParamsError: openai does not support parameters: ['reasoning_effort', 'thinking'], for model=x": true,
		"Unrecognized request argument supplied: thinking":                                                                  true,
		"Unknown parameter: 'thinking'.":                                                                                    true,
		"property 'thinking' is unsupported":                                                                                true,
		"Extra inputs are not permitted, field: 'thinking', value: {'type': 'disabled'}":                                    true,
		`{"detail":[{"type":"extra_forbidden","loc":["body","thinking"],"msg":"Extra inputs are not permitted"}]}`:          true,
		"Additional properties are not allowed ('thinking' was unexpected)":                                                 true,
		"#: extraneous key [thinking] is not permitted, please reformat your input and try again.":                          true,
		"thinking cannot be disabled for this model":                                                                        false,
		"Unsupported parameter: 'tool_choice' is not supported when thinking is enabled":                                    false,
	} {
		server := &choosyServer{refuses: map[string]string{"thinking": said}}
		_, err := newUnitLLM(t, WithBaseURL(gatewayBaseURL), WithModel("DeepSeek-V4.1-Flash"), WithHTTPClient(server)).GenerateContent(
			t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, llms.WithReasoningDisabled())
		assert.Equal(t, isUnknown, err == nil, said)
	}

	for status, isAskedAgain := range map[int]bool{http.StatusUnprocessableEntity: true, http.StatusForbidden: false} {
		server := &choosyServer{refuses: map[string]string{"thinking": litellmRefusesThinking}, status: status}
		_, err := newUnitLLM(t, WithBaseURL(gatewayBaseURL), WithModel("DeepSeek-V4.1-Flash"), WithHTTPClient(server)).GenerateContent(
			t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, llms.WithReasoningDisabled())
		assert.Equal(t, isAskedAgain, err == nil, "%d", status)
	}

	for said, isAskedAgain := range map[string]bool{
		"Unsupported value: 'reasoning.effort' does not support 'none' with this model.": true,
		"Unknown parameter: 'reasoning'.":                                                true,
		"messages.2: property 'reasoning_content' is unsupported":                        false,
	} {
		server := &choosyServer{refuses: map[string]string{"reasoning": said}}
		_, err := newUnitLLM(t, WithBaseURL(gatewayBaseURL), WithModel("my-model"), WithModernReasoningFormat(), WithHTTPClient(server)).GenerateContent(
			t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, llms.WithReasoningDisabled())
		assert.Equal(t, isAskedAgain, err == nil, said)
	}
}

func TestARefusalThatIsNotAboutOffStaysOne(t *testing.T) {
	t.Parallel()

	ask := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}
	thinking := map[string]string{"thinking": litellmRefusesThinking}
	for name, tc := range map[string]struct {
		baseURL, model string
		refuses        map[string]string
		options        []llms.CallOption
	}{
		"a level that was asked for": {gatewayBaseURL, "my-model", map[string]string{"reasoning_effort": litellmRefusesEffort}, []llms.CallOption{llms.WithReasoning(llms.ReasoningHigh, 0)}},
		"the vendor's own route":     {gatewayBaseURL, "deepseek/deepseek-v4-flash", thinking, []llms.CallOption{llms.WithReasoningDisabled()}},
		"a prompt over the window":   {gatewayBaseURL, "my-model", map[string]string{"messages": "maximum context length exceeded, reasoning included"}, []llms.CallOption{llms.WithReasoningDisabled()}},
		"another refusal":            {gatewayBaseURL, "deepseek-v4-flash", map[string]string{"thinking": "thinking cannot be disabled for this model"}, []llms.CallOption{llms.WithReasoningDisabled()}},
		"a field of the caller": {gatewayBaseURL, "deepseek-v4-flash", thinking, []llms.CallOption{
			llms.WithReasoningDisabled(), llms.WithExtraBody(map[string]any{"thinking": map[string]any{"type": "disabled"}}),
		}},
	} {
		server := &choosyServer{refuses: tc.refuses}
		_, err := newUnitLLM(t, WithBaseURL(tc.baseURL), WithModel(tc.model), WithHTTPClient(server)).GenerateContent(t.Context(), ask, tc.options...)
		var refusal *llms.APIError
		require.ErrorAs(t, err, &refusal, name)
		assert.Len(t, server.bodies, 1, name)
	}
}

func TestThinkingWithoutALevelIsTurnedOnInTheTemplate(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		model string
		asked llms.CallOption
		want  map[string]any
	}{
		{"google/gemma-4-31B-it", llms.WithAdaptiveReasoning(""), map[string]any{"enable_thinking": true}},
		{"MiniMaxAI/MiniMax-M3", llms.WithAdaptiveReasoning(""), map[string]any{"thinking_mode": "adaptive"}},
		{"MiniMaxAI/MiniMax-M3", llms.WithAdaptiveReasoning(llms.ReasoningHigh), map[string]any{"thinking_mode": "adaptive"}},
		{"MiniMaxAI/MiniMax-M3", llms.WithReasoning(llms.ReasoningHigh, 0), map[string]any{"thinking_mode": "enabled"}},
	} {
		body, _ := hostCall(t, "http://vllm.internal:8000/v1", tc.model, tc.asked)
		assert.Equal(t, tc.want, body["chat_template_kwargs"], tc.model)
	}
}

func TestAServerThatTakesNoTemplateArgumentAnswersAThinkingCall(t *testing.T) {
	t.Parallel()

	ask := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}
	refuses := map[string]string{"chat_template_kwargs": "property 'chat_template_kwargs' is unsupported"}
	for _, tc := range []struct {
		model  string
		asked  llms.CallOption
		sent   string
		option string
		told   string
	}{
		{"Qwen/Qwen3.8-27B", llms.WithReasoning("xhigh", 0), `"reasoning_effort":"xhigh"`, "WithReasoning", "on"},
		{"google/gemma-4-31B-it", llms.WithAdaptiveReasoning(""), `"model":"google/gemma-4-31B-it"`, "WithAdaptiveReasoning", "adaptive"},
	} {
		server := &choosyServer{refuses: refuses}
		llm := newUnitLLM(t, WithBaseURL("http://vllm.internal:8000/v1"), WithModel(tc.model), WithHTTPClient(server))
		for call := range 2 {
			resp, err := llm.GenerateContent(t.Context(), ask, tc.asked)
			require.NoError(t, err, tc.model)
			require.Len(t, server.bodies, 2+call, "%s: the refusal is met once", tc.model)
			assert.Contains(t, server.bodies[1+call], tc.sent, tc.model)
			require.Len(t, resp.Warnings, 1, tc.model)
			assert.Equal(t, llms.WarningDrop, resp.Warnings[0].Kind, tc.model)
			assert.Equal(t, tc.option, resp.Warnings[0].Option, tc.model)
			assert.Equal(t, tc.told, resp.Warnings[0].Asked, tc.model)
		}
	}

	server := &choosyServer{refuses: refuses}
	_, err := newUnitLLM(t, WithBaseURL("http://vllm.internal:8000/v1"), WithModel("Qwen/Qwen3.8-27B"), WithHTTPClient(server)).GenerateContent(
		t.Context(), ask, llms.WithExtraBody(map[string]any{"chat_template_kwargs": map[string]any{"enable_thinking": true}}))
	require.ErrorContains(t, err, "chat_template_kwargs", "a field of the caller is not taken back")
	assert.Len(t, server.bodies, 1)
}

func TestTheTemplateArgumentsOfTheCallerStayBesideTheSwitch(t *testing.T) {
	t.Parallel()

	extra := map[string]any{"chat_template_kwargs": map[string]any{"preserve_thinking": true}}
	body, _ := hostCall(t, "http://vllm.internal:8000/v1", "Qwen/Qwen3.8-27B", llms.WithReasoningDisabled(), llms.WithExtraBody(extra))

	assert.Equal(t, map[string]any{"enable_thinking": false, "preserve_thinking": true}, body["chat_template_kwargs"])
}

func TestWeightsNamedAfterAClaudeAreNotOne(t *testing.T) {
	t.Parallel()

	const model = "Jackrong/Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled"
	prefilled := []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "Return JSON."), llms.TextParts(llms.ChatMessageTypeAI, "{"),
	}
	doer := &bodyDoer{}
	_, err := newUnitLLM(t, WithBaseURL("http://vllm.internal:8000/v1"), WithModel(model), WithHTTPClient(doer)).
		GenerateContent(t.Context(), prefilled, llms.WithTemperature(1.3), llms.WithTopP(0.7))
	require.NoError(t, err)
	assert.Contains(t, string(doer.body), `"temperature":1.3`)
	assert.Contains(t, string(doer.body), `"top_p":0.7`)
}

func TestWeightsDistilledFromAGeminiAreNotOne(t *testing.T) {
	t.Parallel()

	body, warnings := hostCall(t, "http://vllm.internal:8000/v1", "TeichAI/Qwen3-14B-Gemini-3-Pro-Preview-Distill", llms.WithReasoningDisabled())
	assert.Equal(t, map[string]any{"enable_thinking": false}, body["chat_template_kwargs"])
	assert.Empty(t, warnings)

	body, warnings = hostCall(t, "http://vllm.internal:8000/v1", "vllm/Qwen3.8-27B-Gemini-3-Pro-Distilled", llms.WithReasoning("xhigh", 0))
	assert.Equal(t, "xhigh", body["reasoning_effort"])
	assert.Empty(t, warnings)
}

func TestAServerOfOnesOwnWritesAsManyAnswersOfKimiAsAsked(t *testing.T) {
	t.Parallel()

	body, _ := hostCall(t, "http://vllm.internal:8000/v1", "kimi-k3", llms.WithN(2))
	assert.EqualValues(t, 2, body["n"])
	body, warnings := hostCall(t, "http://api.moonshot.ai/v1", "kimi-k3", llms.WithN(2))
	assert.NotContains(t, body, "n")
	assert.Contains(t, warnings, "WithN")
}

func TestAnOffGoesOutWithTheReasonItWasNotSent(t *testing.T) {
	t.Parallel()

	const (
		always  = "this model always thinks"
		unknown = "the tables hold no switch for this name"
	)
	for _, tc := range []struct{ baseURL, model, want string }{
		{"http://vllm.internal:8000/v1", "Qwen/QwQ-32B", always},
		{"http://vllm.internal:8000/v1", "Qwen/Qwen3-Next-80B-A3B-Thinking", always},
		{"https://api.together.xyz/v1", "mistralai/Ministral-3-14B-Reasoning-2512", "the tables list no thinking of this model"},
		{"https://api.fireworks.ai/inference/v1", "accounts/fireworks/models/qwen3p7-plus", unknown},
		{"https://api.x.ai/v1", "grok-4.20-0309-non-reasoning", ""},
		{"https://api.moonshot.ai/v1", "moonshot-v1-128k", ""},
		{"https://api.mistral.ai/v1", "codestral-latest", ""},
	} {
		body, warnings := hostCall(t, tc.baseURL, tc.model, llms.WithReasoningDisabled())
		require.NotNil(t, body, tc.model)
		assert.Equal(t, tc.want != "", warnings["WithReasoningDisabled"].Kind != "", tc.model)
		assert.True(t, strings.HasPrefix(warnings["WithReasoningDisabled"].Reason, tc.want), "%s: %s", tc.model, warnings["WithReasoningDisabled"].Reason)
	}
	for _, tc := range []struct{ baseURL, model string }{
		{"https://api.fireworks.ai/inference/v1", "accounts/fireworks/models/glm-5p3"},
		{"https://api.groq.com/openai/v1", "qwen-qwq-32b"},
		{"https://openrouter.ai/api/v1", "anthropic/claude-opus-5.6"},
		{"https://openrouter.ai/api/v1", "google/gemini-3.5-flash"},
		{"https://openrouter.ai/api/v1", "qwen/qwen3.8-max"},
	} {
		_, _, err := callRecording(t, tc.baseURL, tc.model, llms.WithReasoningDisabled())
		var off *reasoning.ErrReasoningOffUnsupported
		require.ErrorAs(t, err, &off, tc.model)
	}
}
