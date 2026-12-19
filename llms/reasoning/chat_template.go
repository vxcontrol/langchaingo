package reasoning

import (
	"slices"
	"strings"
)

// ownServerRoute is LiteLLM's prefix for a vLLM server. RouteOn gives it to open
// weights called by their Hugging Face name on a host that is no vendor's.
const ownServerRoute = "hosted_vllm/"

// chatTemplate is how the template of open weights takes their thinking on a server
// that renders it (vLLM, SGLang): by an argument of chat_template_kwargs, and by the
// levels it lists in reasoning_effort. Qwen3.8 and DeepSeek V4.1 refuse any other.
type chatTemplate struct {
	argument string
	efforts  []string
	releases []string
}

var chatTemplates = []chatTemplate{
	{"enable_thinking", []string{"low", "high", "xhigh"}, []string{"qwen/qwen4"}},
	{"enable_thinking", []string{"low", "medium", "xhigh"}, []string{"qwen/qwen3.8"}},
	{"enable_thinking", []string{"high", "max"}, []string{"zai-org/glm-5.2"}},
	{"enable_thinking", []string{"low", "high", "max"}, []string{"deepseek-ai/deepseek-v4.1", "deepseek-ai/deepseek-flash"}},
	{"thinking", []string{"low", "high", "max"}, []string{"deepseek-ai/deepseek-v4"}},
	{"thinking", nil, []string{"moonshotai/kimi-k2.5", "moonshotai/kimi-k2.6"}},
	{"enable_thinking", nil, []string{
		"qwen/qwen3", "qwen/qwen3.5", "qwen/qwen3.6", "google/gemma-4",
		"zai-org/glm-4.5", "zai-org/glm-4.6", "zai-org/glm-4.7", "zai-org/glm-5", "zai-org/glm-5.1",
	}},
}

func chatTemplateOf(route string) (chatTemplate, bool) {
	name, own := strings.CutPrefix(strings.ToLower(route), ownServerRoute)
	maker, weights, _ := strings.Cut(name, "/")
	if !own || withoutThinkingSwitch(weights) || maker == "qwen" && soldByAlibaba(weights) {
		return chatTemplate{}, false
	}
	if template, ok := listedTemplate(name); ok {
		return template, true
	}
	documented, inherited := InheritedModel(name)
	if !inherited {
		return chatTemplate{}, false
	}
	return listedTemplate(maker + "/" + documented)
}

func withoutThinkingSwitch(weights string) bool {
	return strings.Contains(weights, "-thinking") || strings.Contains(weights, "-instruct") || strings.Contains(weights, "-coder")
}

func soldByAlibaba(weights string) bool {
	return strings.Contains(weights, "-max") || strings.Contains(weights, "-plus") || strings.Contains(weights, "-flash")
}

func listedTemplate(name string) (chatTemplate, bool) {
	for _, template := range chatTemplates {
		for _, release := range template.releases {
			if rest, ok := strings.CutPrefix(name, release); ok && (rest == "" || rest[0] == '-') {
				return template, true
			}
		}
	}
	return chatTemplate{}, false
}

// ChatTemplateSwitch returns the argument of chat_template_kwargs that turns the
// thinking of a route on and off, or "" when the route has no such argument.
func ChatTemplateSwitch(route string) string {
	template, _ := chatTemplateOf(route)
	return template.argument
}

// ChatTemplateOffSwitch returns the argument OffChatTemplate sets to false on a route:
// its own, or that of the release InheritedOffWire took the wire from.
func ChatTemplateOffSwitch(route string) string {
	for _, release := range append([]string{route}, releasesBelow(route)...) {
		if argument := ChatTemplateSwitch(release); argument != "" {
			return argument
		}
	}
	return ""
}

// ChatTemplateEffort raises an effort to the next level the template of a route
// lists, the way the vendors' own APIs read the levels their model does not have.
func ChatTemplateEffort(route, effort string) string {
	template, _ := chatTemplateOf(route)
	want, ranked := openAIEffortRank[effort]
	if !ranked || len(template.efforts) == 0 {
		return effort
	}
	next := slices.IndexFunc(template.efforts, func(level string) bool { return openAIEffortRank[level] >= want })
	if next < 0 {
		next = len(template.efforts) - 1
	}
	return template.efforts[next]
}
