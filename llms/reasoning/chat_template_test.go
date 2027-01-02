package reasoning

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestOpenWeightsOnAServerOfOnesOwnReadTheTemplateOfTheirRelease(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		model, argument string
		efforts         []string
	}{
		{"Qwen/Qwen3-32B", "enable_thinking", nil},
		{"Qwen/Qwen3.5-27B-FP8", "enable_thinking", nil},
		{"Qwen/Qwen3.7-27B", "enable_thinking", nil},
		{"Qwen/Qwen3.8-27B-FP8", "enable_thinking", []string{"low", "medium", "xhigh"}},
		{"Qwen/Qwen3.9-27B-AWQ", "enable_thinking", []string{"low", "medium", "xhigh"}},
		{"Qwen/Qwen4-35B-A3B-FP8", "enable_thinking", []string{"low", "high", "xhigh"}},
		{"Qwen/Qwen5-32B-GGUF", "enable_thinking", []string{"low", "high", "xhigh"}},
		{"zai-org/GLM-4.5-Air-FP8", "enable_thinking", nil},
		{"zai-org/GLM-4.6V", "enable_thinking", nil},
		{"zai-org/GLM-5.1", "enable_thinking", nil},
		{"zai-org/GLM-5.2-FP8", "enable_thinking", []string{"high", "max"}},
		{"deepseek-ai/DeepSeek-V4-Flash-0731", "thinking", []string{"low", "high", "max"}},
		{"deepseek-ai/DeepSeek-V4.1-Flash", "enable_thinking", []string{"low", "high", "max"}},
		{"deepseek-ai/DeepSeek-V5-FP8", "enable_thinking", []string{"low", "high", "max"}},
		{"moonshotai/Kimi-K2.6", "thinking", nil},
		{"google/gemma-4-E4B-it", "enable_thinking", nil},
		{"google/gemma-5-27b-it-FP8", "enable_thinking", nil},
		{"Qwen/Qwen3.8-2.4T-A95B-FP8", "", []string{"low", "medium", "xhigh"}},
	} {
		route := RouteOn(tc.model, "vllm.internal")
		assert.Equal(t, "hosted_vllm/"+tc.model, route)
		assert.Equal(t, route, RouteOn(route, "litellm.internal"))
		assert.Equal(t, tc.argument, ChatTemplateSwitch(route), tc.model)
		assert.True(t, IsReasoningModel(route), tc.model)
		off := map[bool]OffWire{true: OffChatTemplate, false: OffUnsupported}[tc.argument != ""]
		assert.Equal(t, off, ResolveOff(route, ProviderOpenAI), tc.model)
		assert.Equal(t, tc.argument != "", OpenAIReasoningCapsFor(route).CanDisable, tc.model)
		assert.Equal(t, len(tc.efforts) > 0, OpenAIReasoningCapsFor(route).Known, tc.model)
		assert.Equal(t, tc.efforts, DocumentedEfforts(route), tc.model)
	}
	for _, tc := range []struct{ model, host string }{
		{"Qwen/Qwen3-Coder-Next", "vllm.internal"},
		{"Qwen/Qwen3-235B-A22B-Instruct-2507", "vllm.internal"},
		{"Qwen/Qwen3-Next-80B-A3B-Thinking", "vllm.internal"},
		{"Qwen/Qwen3-8B-Base", "vllm.internal"},
		{"Qwen/Qwen3-Embedding-8B", "vllm.internal"},
		{"Qwen/Qwen3-Reranker-8B", "vllm.internal"},
		{"Qwen/Qwen3Guard-Gen-8B", "vllm.internal"},
		{"Qwen/Qwen3-Next-80B-A3B-Instruct:latest", "vllm.internal"},
		{"Qwen/Qwen2.5-72B-Instruct", "vllm.internal"},
		{"Qwen/Qwen2.5-VL-7B", "vllm.internal"},
		{"zai-org/GLM-4-32B-0414", "vllm.internal"},
		{"zai-org/GLM-5.3", "vllm.internal"},
		{"zai-org/GLM-5.4", "vllm.internal"},
		{"deepseek-ai/DeepSeek-V3.2", "vllm.internal"},
		{"deepseek-ai/DeepSeek-R1-0528", "vllm.internal"},
		{"moonshotai/Kimi-K2.7-Code", "vllm.internal"},
		{"moonshotai/Kimi-K3", "vllm.internal"},
		{"google/gemma-4-31b", "vllm.internal"},
		{"google/gemma-5-31b", "vllm.internal"},
		{"google/gemma-3-27b-it", "vllm.internal"},
		{"qwen/qwen4-max", "proxy.internal"},
		{"qwen/qwen3.6-plus", "proxy.internal"},
		{"qwen/qwen3.6-flash", "proxy.internal"},
		{"qwen/qwen4.1-turbo", "proxy.internal"},
		{"qwen3.8-27b", "vllm.internal"},
		{"Qwen/Qwen3.8-27B", "api.deepinfra.com"},
		{"Qwen/Qwen3.8-27B", "router.huggingface.co"},
		{"Qwen/Qwen3.8-27B", ""},
	} {
		assert.Equal(t, tc.model, RouteOn(tc.model, tc.host), tc)
		assert.Empty(t, ChatTemplateSwitch(tc.model), tc)
		if tc.host == "vllm.internal" {
			assert.Empty(t, ChatTemplateSwitch(ownServerRoute+tc.model), tc)
		}
	}
}

func TestAQuantizedReleaseNobodyListedFollowsItsLine(t *testing.T) {
	t.Parallel()

	for model, documented := range map[string]string{
		"Qwen/Qwen4.1-35B-A3B-FP8":            "qwen4-35b-a3b",
		"deepseek-ai/DeepSeek-V4.2-Flash-FP8": "deepseek-v4.1-flash",
		"zai-org/GLM-5.5-FP8":                 "glm-5.4",
		"google/gemma-5-E4B-it":               "gemma-4-26b-a4b-it",
	} {
		release, inherited := InheritedModel(model)
		assert.True(t, inherited, model)
		assert.Equal(t, documented, release, model)
	}
	for _, other := range []string{"Qwen/Qwen4-35B-A3B-FP8", "Qwen/Qwen3.8-27B-FP8", "zai-org/GLM-5.4-FP8", "gpt-5.7-fp8", "grok-4.8-awq"} {
		_, inherited := InheritedModel(other)
		assert.False(t, inherited, other)
	}
}
