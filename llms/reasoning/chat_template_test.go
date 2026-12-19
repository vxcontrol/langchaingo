package reasoning

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestOnlyOpenWeightsOnAServerOfOnesOwnReadTheirTemplate(t *testing.T) {
	t.Parallel()

	for _, template := range chatTemplates {
		for _, release := range template.releases {
			route := RouteOn(release+"-fp8", "vllm.internal")
			assert.Equal(t, "hosted_vllm/"+release+"-fp8", route)
			assert.Equal(t, route, RouteOn(route, "litellm.internal"))
			assert.Equal(t, template.argument, ChatTemplateSwitch(route), route)
			assert.True(t, IsReasoningModel(route), route)
			assert.Equal(t, OffChatTemplate, ResolveOff(route, ProviderOpenAI), route)
			assert.Equal(t, len(template.efforts) > 0, OpenAIReasoningCapsFor(route).Known, route)
			assert.Equal(t, template.efforts, DocumentedEfforts(route), route)
		}
	}
	for _, tc := range []struct{ model, host string }{
		{"Qwen/Qwen3-Coder-Next", "vllm.internal"},
		{"Qwen/Qwen3-235B-A22B-Instruct-2507", "vllm.internal"},
		{"Qwen/Qwen3-Next-80B-A3B-Thinking", "vllm.internal"},
		{"Qwen/Qwen2.5-72B-Instruct", "vllm.internal"},
		{"zai-org/GLM-5.3", "vllm.internal"},
		{"zai-org/GLM-5.5", "vllm.internal"},
		{"moonshotai/Kimi-K4", "vllm.internal"},
		{"qwen/qwen4-max", "proxy.internal"},
		{"qwen/qwen3.6-plus", "proxy.internal"},
		{"qwen/qwen3.6-flash", "proxy.internal"},
		{"qwen3.8-27b", "vllm.internal"},
		{"Qwen/Qwen3.8-27B", "api.deepinfra.com"},
		{"Qwen/Qwen3.8-27B", "router.huggingface.co"},
		{"Qwen/Qwen3.8-27B", ""},
	} {
		assert.Equal(t, tc.model, RouteOn(tc.model, tc.host), tc)
		assert.Empty(t, ChatTemplateSwitch(tc.model), tc)
	}
}
