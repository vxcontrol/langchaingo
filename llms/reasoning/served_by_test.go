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
		{"qwen_cloud/qwen3.8-max", gateway, VendorDashScope},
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
		{"qwen_cloud/qwen3.8-max", "openrouter.ai", VendorUnknown},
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
		"llm.pentagi.net":                    false,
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
		{"qwen_cloud/qwen3.8-max", "litellm.internal", "dashscope/qwen3.8-max"},
		{"Qwen_Cloud/qwen3.8-max", "litellm.internal", "dashscope/qwen3.8-max"},
		{"qwen_cloud/qwen3.8-max", "openrouter.ai", "qwen3.8-max"},
	} {
		if got := DashScopeRoute(tc.model, tc.host); got != tc.want {
			t.Errorf("DashScopeRoute(%q, %q) = %q, want %q", tc.model, tc.host, got, tc.want)
		}
	}
}

func TestAQwenCloudRouteReadsAsItsModelStudioTwin(t *testing.T) {
	t.Parallel()

	for _, name := range []string{"qwen-plus", "qwen3.8-max", "qwen3.6-flash", "kimi-k2.5", "deepseek-v4.1-flash", "glm-5.2"} {
		cloud, studio := "qwen_cloud/"+name, "dashscope/"+name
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
		if takes, shares := DashScopeThinkingBudget("qwen3.8-max", host); takes || shares {
			t.Errorf("DashScopeThinkingBudget(qwen3.8-max, %q) = (%v, %v) off DashScope", host, takes, shares)
		}
	}
}
