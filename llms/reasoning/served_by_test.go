package reasoning

import "testing"

func TestServedBy(t *testing.T) {
	t.Parallel()

	const gateway, vllm = "litellm.internal", "vllm.internal"
	for _, tc := range []struct {
		model, host string
		want        Vendor
	}{
		{"deepseek-v4-pro", "api.deepseek.com", VendorDeepSeek},
		{"glm-5.3", "api.z.ai", VendorZAI},
		{"glm-4.6", "open.bigmodel.cn", VendorZAI},
		{"kimi-k2.6", "api.moonshot.cn", VendorMoonshot},
		{"grok-4.7", "api.x.ai", VendorXAI},
		{"grok-4.7", "us.api.x.ai", VendorXAI},
		{"grok-4.7", "api.grok.com", VendorXAI},
		{"grok-4.7", "us.api.grok.com", VendorXAI},
		{"grok-4.7", "eu-west-1.api.x.ai", VendorXAI},
		{"grok-4.7", "fakeapi.x.ai", VendorUnknown},
		{"MiniMax-M4", "api-us.minimax.io", VendorMiniMax},
		{"mistral-large-4", "api.eu.mistral.ai", VendorMistral},
		{"mistral-large-4", "api.us.mistral.ai", VendorMistral},
		{"mistral-large-4", "docs.mistral.ai", VendorUnknown},
		{"qwen3.8-max", "dashscope.aliyuncs.com", VendorDashScope},
		{"qwen3.8-max", "dashscope-us.aliyuncs.com", VendorDashScope},
		{"qwen3.8-max", "coding-intl.dashscope.aliyuncs.com", VendorDashScope},
		{"qwen3.8-max", "oss-cn-beijing.aliyuncs.com", VendorUnknown},
		{"mistral-large-latest", "api.mistral.ai", VendorMistral},
		{"codestral-latest", "codestral.mistral.ai", VendorMistral},
		{"qwen3.6-plus", "dashscope-intl.aliyuncs.com", VendorDashScope},
		{"qwen3.6-plus", "ws-1.cn-beijing.maas.aliyuncs.com", VendorDashScope},
		{"qwen3.8-max", "maas.qwencloudapi.com", VendorDashScope},
		{"qwen3.8-max", "ap-southeast-1.maas.qwencloudapi.com", VendorDashScope},
		{"qwen3.8-max", "evilmaas.qwencloudapi.com", VendorUnknown},
		{"zai/glm-5.3", "api.deepseek.com", VendorDeepSeek},

		{"deepseek/deepseek-v4-pro", gateway, VendorDeepSeek},
		{"ZAI/glm-5.3", gateway, VendorZAI},
		{"moonshot/kimi-k2.6", gateway, VendorMoonshot},
		{"xai/grok-4.7", gateway, VendorXAI},
		{"mistral/mistral-large-latest", gateway, VendorMistral},
		{"dashscope/qwen3.6-plus", gateway, VendorDashScope},
		{"qwencloud/qwen3.8-max", gateway, VendorDashScope},
		{"qwen_ai_platform/qwen3.8-max", gateway, VendorDashScope},
		{"bigmodel/glm-5.3", gateway, VendorZAI},
		{"deepseek/deepseek-v4-pro", "", VendorDeepSeek},

		{"deepseek-v4-pro", gateway, VendorUnknown},
		{"glm-4.6", vllm, VendorUnknown},
		{"openrouter/deepseek/deepseek-v4-pro", gateway, VendorUnknown},
		{"zai-org/GLM-4.6", vllm, VendorUnknown},
		{"deepseek/deepseek-v4-pro", "openrouter.ai", VendorUnknown},
		{"zai/glm-4.6", "ai-gateway.vercel.sh", VendorUnknown},
		{"deepseek/deepseek-v4-pro", "zenmux.ai", VendorUnknown},
		{"deepseek/deepseek-v4-pro", "api.novita.ai", VendorUnknown},
		{"xai/grok-4.7", "api.orcarouter.ai", VendorUnknown},
		{"qwencloud/qwen3.8-max", "openrouter.ai", VendorUnknown},
		{"gpt-5.5", "api.openai.com", VendorUnknown},
	} {
		if got := ServedBy(tc.model, tc.host); got != tc.want {
			t.Errorf("ServedBy(%q, %q) = %v, want %v", tc.model, tc.host, got, tc.want)
		}
	}
}

func TestPublicProviderHost(t *testing.T) {
	t.Parallel()

	for host, want := range map[string]bool{
		"openrouter.ai":                      true,
		"ai-gateway.vercel.sh":               true,
		"eu.openrouter.ai":                   true,
		"us.api.x.ai":                        true,
		"api.eu.mistral.ai":                  true,
		"api.grok.com":                       true,
		"us.api.grok.com":                    true,
		"api-us.minimax.io":                  true,
		"codestral.mistral.ai":               true,
		"cn-hongkong.dashscope.aliyuncs.com": true,
		"ws-1.cn-beijing.maas.aliyuncs.com":  true,
		"maas.qwencloudapi.com":              true,
		"eu.api.openai.com":                  true,
		"tenant.openai.azure.com":            true,
		"litellm.example.com":                false,
		"litellm.internal":                   false,
		"localhost":                          false,
		"":                                   false,
		"api.openai.com.attacker.internal":   false,
	} {
		if got := PublicProviderHost(host); got != want {
			t.Errorf("PublicProviderHost(%q) = %v, want %v", host, got, want)
		}
	}
}

func TestRouteOn(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct{ model, host, want string }{
		{"deepseek/deepseek-v4-pro", "openrouter.ai", "openrouter/deepseek/deepseek-v4-pro"},
		{"openrouter/deepseek/deepseek-v4-pro", "openrouter.ai", "openrouter/deepseek/deepseek-v4-pro"},
		{"OpenRouter/deepseek/deepseek-v4-pro", "openrouter.ai", "OpenRouter/deepseek/deepseek-v4-pro"},
		{"openrouter/deepseek/deepseek-v4-pro", "litellm.internal", "openrouter/deepseek/deepseek-v4-pro"},
		{"deepseek/deepseek-v4-pro", "eu.openrouter.ai", "openrouter/deepseek/deepseek-v4-pro"},
		{"qwen3.6-plus", "dashscope-intl.aliyuncs.com", "dashscope/qwen3.6-plus"},
		{"qwen3.6-plus", "litellm.internal", "qwen3.6-plus"},
		{"anthropic/claude-sonnet-5", "api.deepinfra.com", "openai/anthropic/claude-sonnet-5"},
		{"openai/anthropic/claude-sonnet-5", "api.deepinfra.com", "openai/anthropic/claude-sonnet-5"},
		{"anthropic/claude-sonnet-5", "openrouter.ai", "openrouter/anthropic/claude-sonnet-5"},
		{"openrouter/anthropic/claude-sonnet-5", "ai-gateway.vercel.sh", "openrouter/anthropic/claude-sonnet-5"},
		{"claude-sonnet-5-5", "api.anthropic.com", "openai/claude-sonnet-5-5"},
		{"claude-sonnet-5", "api.anthropic.com", "claude-sonnet-5"},
		{"anthropic/claude-sonnet-5-5", "litellm.internal", "anthropic/claude-sonnet-5-5"},
		{"claude-sonnet-5", "", "claude-sonnet-5"},
		{"qwen4-max", "litellm.internal", "dashscope/qwen4-max"},
		{"openai/qwen4-35b-a3b", "litellm.internal", "dashscope/qwen4-35b-a3b"},
		{"qwen4-max", "api.deepinfra.com", "qwen4-max"},
		{"qwen4:35b", "litellm.internal", "qwen4:35b"},
		{"qwen4-max", "", "qwen4-max"},
		{"vllm/qwen3.6-27b", "litellm.internal", "hosted_vllm/qwen/qwen3.6-27b"},
		{"HOSTED_VLLM/Kimi-K2.6", "litellm.internal", "hosted_vllm/moonshotai/Kimi-K2.6"},
		{"vllm/minimax-m3", "litellm.internal", "hosted_vllm/minimaxai/minimax-m3"},
		{"vllm/minimax-m2.7", "litellm.internal", "vllm/minimax-m2.7"},
		{"vllm/unsloth/Qwen3.6-27B", "litellm.internal", "vllm/unsloth/Qwen3.6-27B"},
		{"vllm/qwen3.6-27b", "api.deepinfra.com", "vllm/qwen3.6-27b"},
	} {
		if got := RouteOn(tc.model, tc.host); got != tc.want {
			t.Errorf("RouteOn(%q, %q) = %q, want %q", tc.model, tc.host, got, tc.want)
		}
	}
}

func TestDashScopeRoute(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct{ model, host, want string }{
		{"qwen3.6-plus", "dashscope-intl.aliyuncs.com", "dashscope/qwen3.6-plus"},
		{"dashscope/qwen3.6-plus", "dashscope-intl.aliyuncs.com", "dashscope/qwen3.6-plus"},
		{"dashscope/qwen3.6-plus", "litellm.internal", "dashscope/qwen3.6-plus"},
		{"qwen3.6-plus", "litellm.internal", "qwen3.6-plus"},
		{"qwen3.6-plus", "vllm.internal", "qwen3.6-plus"},
		{"dashscope/qwq-plus", "ai-gateway.vercel.sh", "qwq-plus"},
		{"DashScope/QwQ-Plus", "openrouter.ai", "QwQ-Plus"},
		{"qwen3.8-max", "maas.qwencloudapi.com", "dashscope/qwen3.8-max"},
		{"qwencloud/qwen3.8-max", "litellm.internal", "dashscope/qwen3.8-max"},
		{"QwenCloud/qwen3.8-max", "litellm.internal", "dashscope/qwen3.8-max"},
		{"qwencloud/qwen3.8-max", "openrouter.ai", "qwen3.8-max"},
	} {
		if got := DashScopeRoute(tc.model, tc.host); got != tc.want {
			t.Errorf("DashScopeRoute(%q, %q) = %q, want %q", tc.model, tc.host, got, tc.want)
		}
	}
}

func TestAQwenCloudRouteReadsAsItsModelStudioTwin(t *testing.T) {
	t.Parallel()

	for _, name := range []string{"qwen-plus", "qwen3.8-max", "qwen3.6-flash", "kimi-k2.5", "deepseek-v4.1-flash", "glm-5.2"} {
		cloud, studio := "qwencloud/"+name, "dashscope/"+name
		if got, want := ResolveOff(cloud, ProviderOpenAI), ResolveOff(studio, ProviderOpenAI); got != want {
			t.Errorf("ResolveOff(%q) = %v, want %v as %s", cloud, got, want, studio)
		}
		if got, want := TakesNoThinkingDepth(cloud), TakesNoThinkingDepth(studio); got != want {
			t.Errorf("TakesNoThinkingDepth(%q) = %v, want %v as %s", cloud, got, want, studio)
		}
		if got, want := ThinkingOptIn(cloud), ThinkingOptIn(studio); got != want {
			t.Errorf("ThinkingOptIn(%q) = %v, want %v as %s", cloud, got, want, studio)
		}
		if got, want := DashScopeTakesNoTopK(cloud), DashScopeTakesNoTopK(studio); got != want {
			t.Errorf("DashScopeTakesNoTopK(%q) = %v, want %v as %s", cloud, got, want, studio)
		}
	}
}

func TestTheHostAwareDashScopeRulesHoldOnlyWhereDashScopeServesTheModel(t *testing.T) {
	t.Parallel()

	for _, host := range []string{"vllm.internal", "openrouter.ai", ""} {
		if DashScopeThinkingRequiresStream("qwen3-32b", host) {
			t.Errorf("DashScopeThinkingRequiresStream(qwen3-32b, %q) = true off DashScope", host)
		}
		takes, shares := DashScopeThinkingBudget("qwen3.8-max", host)
		if want := host == "vllm.internal"; takes != want || shares {
			t.Errorf("DashScopeThinkingBudget(qwen3.8-max, %q) = (%v, %v), want (%v, false)", host, takes, shares, want)
		}
	}
}
