package vendorcontracts

import (
	"errors"
	"fmt"
	"net/url"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

const (
	hostOpenAI    = "api.openai.com/v1"
	hostAnthropic = "api.anthropic.com/v1"
	hostGemini    = "generativelanguage.googleapis.com"
	hostVertex    = "aiplatform.googleapis.com"
	hostBedrock   = "bedrock-runtime.us-east-1.amazonaws.com"
	hostXAI       = "api.x.ai/v1"
	hostDeepSeek  = "api.deepseek.com"
	hostMoonshot  = "api.moonshot.ai/v1"
	hostMiniMax   = "api.minimax.io/v1"
	hostZAI       = "api.z.ai/api/paas/v4"
	hostDashScope = "dashscope-intl.aliyuncs.com/compatible-mode/v1"
	hostMistral   = "api.mistral.ai/v1"
	hostGateway   = "litellm.internal:4000/v1"
	hostVLLM      = "vllm.internal:8000/v1"
)

func tellingAsks() []ask {
	return []ask{
		{}, {off: true}, {budget: 4096, maxTokens: 16000}, {temperature: 0.3}, {topP: 0.5}, {stop: []string{"END"}},
		{tools: true}, {tools: true, force: "any"}, {tools: true, force: "named"}, {json: true}, {schema: true},
		{effort: llms.ReasoningHigh, tools: true, force: "named"}, {effort: llms.ReasoningHigh, temperature: 0.3},
		{effort: llms.ReasoningMinimal}, {effort: llms.ReasoningLow}, {effort: llms.ReasoningMedium},
		{effort: llms.ReasoningHigh}, {effort: llms.ReasoningXHigh}, {effort: llms.ReasoningMax},
	}
}

func named(door, host, model string) *subject {
	metadata := &contract{effort: effortRule{accepted: []string{"low", "medium", "high"}}}
	return &subject{door: door, host: host, model: model, apis: map[string]*contract{"": metadata}}
}

func (o outcome) inherits() bool {
	return slices.ContainsFunc(o.warnings, func(w llms.Warning) bool { return w.Kind == llms.WarningInherit })
}

func (o outcome) request() map[string]any {
	if len(o.sent) == 0 {
		return nil
	}
	body := make(map[string]any)
	for key, value := range o.sent[0].body {
		if key != "model" {
			body[key] = value
		}
	}
	body["api"] = o.sent[0].api
	return body
}

func describe(o outcome) string {
	if len(o.sent) == 0 {
		return fmt.Sprintf("refused: %v", o.err)
	}
	return o.sent[0].path + " " + o.sent[0].raw
}

func nameOnWire(s *subject, e exchange) string {
	switch s.door {
	case "googleai", "vertex":
		_, name, _ := strings.Cut(e.path, "/models/")
		name, _, _ = strings.Cut(name, ":")
		return name
	case "bedrock":
		name := strings.TrimPrefix(e.path, "/model/")
		name = strings.TrimSuffix(strings.TrimSuffix(name, "/converse-stream"), "/converse")
		if plain, err := url.PathUnescape(name); err == nil {
			return plain
		}
		return name
	}
	name, _ := e.body["model"].(string)
	return name
}

var spelledReleases = []struct {
	door, host, listed string
	written            []string
}{
	{"openai", hostOpenAI, "gpt-6.1-sol", []string{"GPT-6.1-Sol", "gpt-6.1-sol-2026-09-29"}},
	{"openai", hostOpenAI, "gpt-6-luna", []string{"GPT-6-LUNA", "gpt-6-luna-2026-09-22"}},
	{"openai", hostOpenAI, "gpt-6-sol", []string{"gpt-6.0-sol"}},
	{"openai", hostOpenAI, "gpt-5.4-mini", []string{"gpt-5.4-mini-2026-03-17"}},
	{"openai", hostOpenAI, "gpt-5.4", []string{"gpt-5.4-2026-03-05"}},
	{"openai", hostOpenAI, "gpt-4.1", []string{"gpt-4.1-2025-04-14", "ft:gpt-4.1-2025-04-14:acme::abc123"}},
	{"openai", hostGateway, "gpt-6.1-sol", []string{"openai/gpt-6.1-sol"}},
	{"openai", "acme.openai.azure.com/openai/v1", "gpt-5", []string{"gpt-5-prod", "GPT-5-eastus2", "gpt-5-mini-prod"}},
	{"openai", "acme.openai.azure.com/openai/v1", "gpt-5.4", []string{"gpt-5.4-prod"}},
	{"openai", "acme.openai.azure.com/openai/v1", "gpt-6.1-terra", []string{"gpt-6-1-terra", "GPT-6.1-Terra-eastus2"}},
	{"openai", hostGateway, "moonshot/kimi-k3", []string{"moonshot/Kimi-K3"}},
	{"openai", hostGateway, "kimi-k3", []string{"Kimi-K3", "openai/kimi-k3"}},
	{"openai", hostGateway, "zai/glm-5.3", []string{"zai/GLM-5.3"}},

	{"anthropic", hostAnthropic, "claude-opus-5-5", []string{
		"Claude-Opus-5-5", "claude-opus-5-5-20260922", "claude-opus-5-5-latest", "claude-opus-5.5", "anthropic/claude-opus-5-5",
	}},
	{"anthropic", hostAnthropic, "claude-sonnet-5-5", []string{"claude-sonnet-5-5-20260928", "CLAUDE-SONNET-5-5"}},
	{"anthropic", hostAnthropic, "claude-opus-5-6", []string{"Claude-Opus-5-6", "claude-opus-5.6", "anthropic/claude-opus-5-6", "claude-opus-latest"}},
	{"anthropic", hostAnthropic, "claude-sonnet-5-6", []string{"claude-sonnet-5.6", "CLAUDE-SONNET-5-6", "claude-sonnet-latest"}},
	{"anthropic", hostAnthropic, "claude-haiku-4-5", []string{"claude-haiku-4-5-20251001", "claude-haiku-4-5-latest"}},

	{"googleai", hostGemini, "gemini-3.8-flash", []string{
		"models/gemini-3.8-flash", "Gemini-3.8-Flash", "gemini-3.8-flash-001", "gemini-flash-latest",
	}},
	{"googleai", hostGemini, "gemini-3.5-flash-lite", []string{
		"models/gemini-3.5-flash-lite", "gemini-3.5-flash-lite-001", "gemini-flash-lite-latest",
	}},
	{"googleai", hostGemini, "gemini-3.1-pro-preview", []string{
		"models/gemini-3.1-pro-preview", "gemini-3.1-pro-preview-customtools", "gemini-pro-latest",
	}},
	{"googleai", hostGemini, "gemini-2.5-flash-lite", []string{"gemini-2.5-flash-lite-preview-09-2025"}},
	{"googleai", hostGemini, "gemma-4-31b-it", []string{"models/gemma-4-31b-it"}},
	{"googleai", hostGemini, "gemini-4-carbon", []string{"gemini-4.0-carbon"}},
	{"vertex", hostVertex, "gemini-3.8-flash", []string{"gemini-3.8-flash-001"}},

	{"bedrock", hostBedrock, "us.anthropic.claude-opus-5-5", []string{
		"anthropic.claude-opus-5-5", "eu.anthropic.claude-opus-5-5", "au.anthropic.claude-opus-5-5",
		"jp.anthropic.claude-opus-5-5", "global.anthropic.claude-opus-5-5",
		"arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-opus-5-5",
		"arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-opus-5-5",
	}},
	{"bedrock", hostBedrock, "us.anthropic.claude-haiku-5-5", []string{"ca.anthropic.claude-haiku-5-5", "in.anthropic.claude-haiku-5-5"}},
	{"bedrock", hostBedrock, "us.anthropic.claude-haiku-4-5-20251001-v1:0", []string{
		"in.anthropic.claude-haiku-4-5-20251001-v1:0", "jp.anthropic.claude-haiku-4-5-20251001-v1:0",
	}},
	{"bedrock", hostBedrock, "us.amazon.nova-2-lite-v1:0", []string{"amazon.nova-2-lite-v1:0", "jp.amazon.nova-2-lite-v1:0"}},
	{"bedrock", hostBedrock, "openai.gpt-oss-120b-1:0", []string{"us-gov.openai.gpt-oss-120b-1:0"}},
	{"bedrock", hostBedrock, "us.xai.grok-4.7", []string{"global.xai.grok-4.7"}},
	{"bedrock", hostBedrock, "us.moonshotai.kimi-k3", []string{"in.moonshotai.kimi-k3", "global.moonshotai.kimi-k3"}},

	{"openai", hostXAI, "grok-4.7", []string{"grok-4.7-latest", "Grok-4.7"}},
	{"openai", hostXAI, "grok-4.5", []string{"grok-4.5-latest", "grok-build-latest"}},
	{"openai", hostXAI, "grok-4.3", []string{"grok-4.3-latest"}},
	{"openai", hostXAI, "grok-4.20-0309-reasoning", []string{
		"grok-4.20", "grok-4.20-reasoning", "grok-4.20-0309", "grok-4.20-reasoning-latest", "grok-4.20-beta",
	}},
	{"openai", hostXAI, "grok-4.20-0309-non-reasoning", []string{"grok-4.20-non-reasoning", "grok-4.20-non-reasoning-latest"}},

	{"openai", hostDeepSeek, "deepseek-flash", []string{"DeepSeek-Flash", "deepseek-v4-flash", "deepseek-v4-flash-vision-exp"}},
	{"openai", hostDeepSeek, "deepseek-v4-pro", []string{"DeepSeek-V4-Pro"}},
	{"openai", hostMoonshot, "kimi-k3", []string{"Kimi-K3"}},
	{"openai", hostMiniMax, "MiniMax-M4", []string{"minimax-m4", "MINIMAX-M4"}},
	{"openai", hostZAI, "glm-5.3", []string{"GLM-5.3"}},
	{"openai", hostZAI, "glm-5.3-flash", []string{"GLM-5.3-Flash", "glm-5.3-flashx", "glm-5.3-flashx-legal"}},
	{"openai", hostDashScope, "qwen3.8-max", []string{"Qwen3.8-Max", "qwen3.8-max-0902", "qwen3.8-max-2026-09-02"}},
	{"openai", hostDashScope, "qwen3.7-max", []string{"qwen3.7-max-2026-05-20", "qwen3.7-max-2026-06-08"}},
	{"openai", hostDashScope, "qwen3.6-plus", []string{"qwen3.6-plus-2026-04-02"}},
	{"openai", hostDashScope, "qwen-plus", []string{"qwen-plus-latest", "qwen-plus-2025-12-01", "qwen-plus-us", "qwen-plus-2025-12-01-us"}},
	{"openai", hostDashScope, "qwen3.6-flash", []string{"qwen3.6-flash-us"}},
	{"openai", hostDashScope, "qwen3-vl-flash", []string{
		"qwen3-vl-flash-us", "qwen3-vl-flash-2025-10-15", "qwen3-vl-flash-2026-01-22", "qwen3-vl-flash-2026-01-22-us",
	}},
	{"openai", hostDashScope, "glm-5.3", []string{"glm-5.3-prime"}},
	{"openai", hostMistral, "mistral-small-2603", []string{"mistral-small-latest", "Mistral-Small-2603"}},
	{"openai", hostMistral, "mistral-medium-3-5", []string{"mistral-medium-latest"}},
	{"openai", hostMistral, "zai-glm-5-3", []string{"zai-glm-5", "zai-glm-latest"}},
	{"openai", hostMistral, "mistral-5-flash", []string{"mistral-5-0-flash", "mistral-5-0-flash-2612"}},
	{"openai", "openrouter.ai/api/v1", "mistralai/mistral-large-4-0", []string{"mistralai/mistral-large-4-0-20261006"}},
	{"openai", hostDeepSeek, "deepseek-v4-pro", []string{"deepseek-v4.0-pro"}},
	{"openai", hostDashScope, "glm-5", []string{"glm-5.0"}},
	{"openai", hostMistral, "mistral-5-nano", []string{"mistral-5-0-nano"}},

	{"openai", hostVLLM, "glm-5.3", []string{"zai-org/GLM-5.3", "zai-org/GLM-5.3-FP8", "zai-org/GLM-5.3-AWQ", "unsloth/GLM-5.3-GGUF"}},
	{"openai", hostVLLM, "Qwen/Qwen3.8-27B", []string{"Qwen/Qwen3.8-27B-FP8", "Qwen/Qwen3.8-27B-AWQ", "Qwen/Qwen3.8-27B-GPTQ-Int4"}},
	{"openai", hostVLLM, "unsloth/Qwen3.8-27B", []string{"unsloth/Qwen3.8-27B-GGUF"}},
	{"openai", hostVLLM, "deepseek-ai/DeepSeek-V4-Pro", []string{"deepseek-ai/DeepSeek-V4-Pro-FP8", "deepseek-ai/deepseek-v4-pro"}},
	{"openai", hostVLLM, "MiniMaxAI/MiniMax-M3", []string{"MiniMaxAI/MiniMax-M3-AWQ", "vllm/MiniMax-M3"}},
	{"openai", hostVLLM, "moonshotai/Kimi-K3", []string{"moonshotai/Kimi-K3-FP8"}},
	{"openai", hostVLLM, "gpt-oss-120b", []string{"openai/gpt-oss-120b", "unsloth/gpt-oss-120b-GGUF"}},
}

func TestEverySpellingOfAReleaseGetsItsRow(t *testing.T) {
	t.Parallel()

	for _, tc := range spelledReleases {
		listed := named(tc.door, tc.host, tc.listed)
		for _, name := range tc.written {
			written := named(tc.door, tc.host, name)
			t.Run(written.name(), func(t *testing.T) {
				t.Parallel()

				for _, a := range tellingAsks() {
					sameTreatment(t, listed, written, a)
				}
			})
		}
	}
}

func sameTreatment(t *testing.T, listed, written *subject, a ask) {
	t.Helper()

	want, err := listed.call(a, true)
	require.NoError(t, err)
	got, err := written.call(a, true)
	require.NoError(t, err)
	if reflect.TypeOf(want.err) != reflect.TypeOf(got.err) || !reflect.DeepEqual(want.request(), got.request()) {
		t.Errorf("door=%s host=%s model=%s\n\toption: %s\n\twant:   as %s: %s\n\tgot:    %s",
			written.door, written.host, written.model, a, listed.model, describe(want), describe(got))
	}
	if got.inherits() && !want.inherits() {
		t.Errorf("door=%s host=%s model=%s\n\toption: %s\n\twant:   the row of %s\n\tgot:    an inherited one: %v",
			written.door, written.host, written.model, a, listed.model, got.warnings)
	}
	if len(got.sent) == 0 {
		return
	}
	if sent := nameOnWire(written, got.sent[0]); sent != strings.TrimPrefix(written.model, "models/") {
		t.Errorf("door=%s host=%s model=%s\n\twant:   the name as the caller wrote it\n\tgot:    %s",
			written.door, written.host, written.model, sent)
	}
}

func TestANameNoVendorDocumentsPassesUntouched(t *testing.T) {
	t.Parallel()

	for _, s := range []*subject{
		named("openai", hostOpenAI, "acme-house-model"), named("openai", hostGateway, "Team-A/My_Model:v2"),
		named("openai", hostVLLM, "/models/acme-13b-Q4_K_M.gguf"), named("openai", hostMistral, "ft:acme:model:abc123"),
		named("anthropic", hostAnthropic, "acme-house-model"), named("googleai", hostGemini, "acme-house-model"),
		named("bedrock", hostBedrock, "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abcd1234"),
		named("ollama", "localhost:11434", "acme/house-model:13b-q4_K_M"),
		named("openai", hostVLLM, "Jackrong/Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled"),
		named("openai", hostVLLM, "Qwen3.5-27B-Claude-Opus-5-Distilled"),
		named("openai", "localhost:11434/v1", "hf.co/TeichAI/GLM-4.7-Flash-Claude-Opus-4.5-High-Reasoning-Distill-GGUF:Q4_K_M"),
		named("ollama", "localhost:11434", "reedmayhew/claude-3.7-sonnet-reasoning-gemma3-12b"),
	} {
		t.Run(s.name(), func(t *testing.T) {
			t.Parallel()

			for _, a := range []ask{
				{temperature: 0.3}, {topP: 0.5}, {stop: []string{"END"}}, {maxTokens: 5000}, {tools: true}, {schema: true},
			} {
				o, err := s.call(a, true)
				require.NoError(t, err)
				if len(o.sent) == 0 {
					t.Errorf("%s: %s: want a request, the vendor decides; got %v", s.name(), a, o.err)
					continue
				}
				if sent := nameOnWire(s, o.sent[0]); sent != s.model {
					t.Errorf("%s: want the name untouched, got %s", s.name(), sent)
				}
				if o.inherits() {
					t.Errorf("%s: %s: want no inherited row, got %v", s.name(), a, o.warnings)
				}
				var f findings
				free := undocumented(t, s)
				checkSampling(&f, free, a, o, o.sent[0])
				checkStop(&f, free, a, o, o.sent[0])
				checkLimit(&f, free, a, o, o.sent[0])
				for _, p := range f.items {
					t.Errorf("%s: %s: want %s, got %s", s.name(), p.option, p.want, p.got)
				}
			}
		})
	}
}

func undocumented(t *testing.T, s *subject) *contract {
	t.Helper()

	limits := map[string]string{
		"openai": "max_completion_tokens|max_tokens", "anthropic": "max_tokens", "googleai": "generationConfig.maxOutputTokens",
		"bedrock": "inferenceConfig.maxTokens", "ollama": "options.num_predict",
	}
	row, err := parseContract(map[string]string{
		"door": s.door, "host": s.host, "model": s.model, "thinks": "never", "off": silent, "effort": silent, "budget": silent,
		"sampling": "off:0..2,0..1", "stop": yes, "forced_tool": silent, "json_object": silent, "json_schema": silent,
		"limit": limits[s.door], "replay": silent, "never": "-", "source": "the vendor's API decides",
	})
	require.NoError(t, err)
	return row
}

// statedForTheAPI names what a vendor refuses on its whole API, so that a
// version nobody listed is refused too.
func statedForTheAPI(s *subject, err error) bool {
	var (
		choice *reasoning.ErrForcedToolChoiceUnsupported
		stop   *reasoning.ErrStopWordsUnsupported
		schema *llms.ErrStructuredOutputUnsupported
	)
	route, _, _ := strings.Cut(s.model, "/")
	switch {
	case s.host == hostXAI:
		return errors.As(err, &stop)
	case s.host == hostOpenAI:
		return errors.As(err, &stop)
	case s.host == hostDeepSeek, s.host == hostZAI, s.host == hostMiniMax, route == "zai":
		return errors.As(err, &choice) || errors.As(err, &schema)
	case s.host == hostMoonshot, s.host == hostBedrock, route == "moonshot":
		return errors.As(err, &choice)
	case s.host == hostDashScope:
		return errors.As(err, &choice) || errors.As(err, &schema) && !strings.HasPrefix(s.model, "qwen")
	}
	return false
}

func TestTheNextVersionFollowsTheNewestListedRelease(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		door, host, newest string
		next               []string
	}{
		{"openai", hostOpenAI, "gpt-6.3-astra", []string{"gpt-6.4-astra", "gpt-7-astra"}},
		{"openai", hostOpenAI, "gpt-6.2-sol", []string{"gpt-6.4-sol", "gpt-7-sol"}},
		{"openai", hostOpenAI, "gpt-6.1-terra", []string{"gpt-6.2-terra", "gpt-7-terra"}},
		{"openai", hostOpenAI, "gpt-6-luna", []string{"gpt-6.1-luna", "gpt-7-luna"}},
		{"openai", hostOpenAI, "gpt-5.5-pro", []string{"gpt-6.4-pro"}},

		{"anthropic", hostAnthropic, "claude-fable-5-2", []string{"claude-fable-5-3", "claude-fable-6"}},
		{"anthropic", hostAnthropic, "claude-opus-5-6", []string{"claude-opus-5-7", "claude-opus-6"}},
		{"anthropic", hostAnthropic, "claude-sonnet-5-6", []string{"claude-sonnet-5-7", "claude-sonnet-6"}},
		{"anthropic", hostAnthropic, "claude-haiku-5-5", []string{"claude-haiku-5-6", "claude-haiku-6"}},
		{"bedrock", hostBedrock, "us.anthropic.claude-opus-5-6", []string{"us.anthropic.claude-opus-6"}},
		{"bedrock", hostBedrock, "us.anthropic.claude-sonnet-5-6", []string{"us.anthropic.claude-sonnet-6"}},
		{"bedrock", hostBedrock, "us.zai.glm-5.4", []string{"us.zai.glm-5.5"}},
		{"bedrock", hostBedrock, "us.xai.grok-4.7", []string{"us.xai.grok-4.8"}},
		{"bedrock", hostBedrock, "us.openai.gpt-6.2-sol", []string{"us.openai.gpt-6.4-sol"}},

		{"googleai", hostGemini, "gemini-3.8-flash", []string{"gemini-3.9-flash"}},
		{"googleai", hostGemini, "gemini-3.5-flash-lite", []string{"gemini-3.9-flash-lite"}},
		{"googleai", hostGemini, "gemini-3.1-pro-preview", []string{"gemini-3.9-pro"}},
		{"googleai", hostGemini, "gemini-4-carbon", []string{"gemini-4.1-carbon", "gemini-5-carbon"}},
		{"googleai", hostGemini, "gemini-4-neon", []string{"gemini-4.1-neon", "gemini-5-neon"}},
		{"googleai", hostGemini, "gemini-4-hydrogen", []string{"gemini-4.1-hydrogen"}},
		{"vertex", hostVertex, "gemini-4-neon", []string{"gemini-5-neon"}},

		{"openai", hostXAI, "grok-4.7", []string{"grok-4.8", "grok-5"}},
		{"openai", hostDeepSeek, "deepseek-flash", []string{"deepseek-v4.5-flash", "deepseek-v5-flash", "deepseek-v5-pro"}},
		{"openai", hostMoonshot, "kimi-k3.1-pro", []string{"kimi-k3.2-pro", "kimi-k4-pro"}},
		{"openai", hostMoonshot, "kimi-k3", []string{"kimi-k4"}},
		{"openai", hostMiniMax, "MiniMax-M4", []string{"MiniMax-M4.1", "MiniMax-M5"}},
		{"openai", hostMiniMax, "MiniMax-M3.1-Flash", []string{"MiniMax-M4.1-Flash"}},
		{"openai", hostZAI, "glm-5.4", []string{"glm-5.5", "glm-6"}},
		{"openai", hostZAI, "glm-5.3-flash", []string{"glm-5.5-flash"}},
		{"openai", hostDashScope, "qwen4-max", []string{"qwen4.1-max", "qwen5-max"}},
		{"openai", hostDashScope, "qwen3.8-flash", []string{"qwen3.9-flash"}},
		{"openai", hostDashScope, "glm-5.4", []string{"glm-5.5"}},
		{"openai", hostDashScope, "kimi-k3.1-pro", []string{"kimi-k3.2-pro"}},
		{"openai", hostDashScope, "deepseek-v4.1-flash", []string{"deepseek-v4.2-flash"}},
		{"openai", hostGateway, "moonshot/kimi-k3.1-pro", []string{"moonshot/kimi-k3.2-pro"}},
		{"openai", hostGateway, "zai/glm-5.4", []string{"zai/glm-5.5"}},
	} {
		newest := named(tc.door, tc.host, tc.newest)
		for _, name := range tc.next {
			next := named(tc.door, tc.host, name)
			t.Run(next.name(), func(t *testing.T) {
				t.Parallel()

				for _, a := range tellingAsks() {
					follows(t, newest, next, a)
				}
			})
		}
	}
}

func follows(t *testing.T, newest, next *subject, a ask) {
	t.Helper()

	want, err := newest.call(a, true)
	require.NoError(t, err)
	got, err := next.call(a, true)
	require.NoError(t, err)

	fail := func(expected string) {
		t.Helper()
		t.Errorf("door=%s host=%s model=%s\n\toption: %s\n\twant:   %s\n\tgot:    %s\n\twarned: %v",
			next.door, next.host, next.model, a, expected, describe(got), got.warnings)
	}
	switch {
	case len(got.sent) == 0 && len(want.sent) > 0:
		fail("a request as " + newest.model + " sends: " + describe(want))
	case len(got.sent) == 0:
		if !statedForTheAPI(next, got.err) {
			fail("a request with a warning: only " + newest.model + " is documented to refuse this")
		}
	case !got.inherits():
		fail("a warning that the rules of " + newest.model + " were applied")
	case len(want.sent) > 0 && !reflect.DeepEqual(want.request(), got.request()):
		fail("the request of " + newest.model + ": " + describe(want))
	case len(want.sent) == 0 && !statesTheEffort(got, a):
		fail("the effort as asked or named by a warning, where " + newest.model + " refuses")
	}
}

func statesTheEffort(o outcome, a ask) bool {
	_, level := effortOnWire(o.sent[0].body)
	return level == "" || level == string(a.effort) ||
		slices.ContainsFunc(o.warnings, func(w llms.Warning) bool { return w.Sent == level })
}
