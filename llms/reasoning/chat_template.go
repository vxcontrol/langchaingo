package reasoning

import (
	"slices"
	"strings"
)

// ownServerRoute is LiteLLM's prefix for a vLLM server. RouteOn gives it, before the
// Hugging Face name, to open weights on a host that is no vendor's.
const ownServerRoute = "hosted_vllm/"

// chatTemplate is how the template of open weights takes their thinking on a server
// that renders it (vLLM, SGLang): by an argument of chat_template_kwargs, and by the
// levels it lists in reasoning_effort. Qwen3.8 and DeepSeek V4.1 refuse any other.
// A row holds until the next one of its family, a row without a version for the weights
// it names; weights without an argument always think and refuse to be told otherwise.
type chatTemplate struct {
	family       string
	major, minor int
	argument     string
	efforts      []string
}

var chatTemplates = []chatTemplate{
	{"qwen/qwen", 3, 0, "enable_thinking", nil},
	{"qwen/qwen", 3, 8, "enable_thinking", []string{"low", "medium", "xhigh"}},
	{"qwen/qwen3.8-2.4t", 0, 0, "", []string{"low", "medium", "xhigh"}},
	{"qwen/qwen", 4, 0, "enable_thinking", []string{"low", "high", "xhigh"}},
	{"zai-org/glm-", 4, 5, "enable_thinking", nil},
	{"zai-org/glm-", 5, 2, "enable_thinking", []string{"high", "max"}},
	{"zai-org/glm-", 5, 3, "", nil},
	{"deepseek-ai/deepseek-v", 4, 0, "thinking", []string{"low", "high", "max"}},
	{"deepseek-ai/deepseek-v", 4, 1, "enable_thinking", []string{"low", "high", "max"}},
	{"moonshotai/kimi-k", 2, 5, "thinking", nil},
	{"moonshotai/kimi-k", 3, 0, "", nil},
	{"google/gemma-", 4, 0, "enable_thinking", nil},
	{"minimaxai/minimax-m", 3, 0, thinkingMode, nil},
	{"minimaxai/minimax-m", 3, 1, "", []string{"low", "medium", "high", "xhigh", "max"}},
}

const thinkingMode = "thinking_mode"

func ownServerRouteOf(model string) (string, bool) {
	name, onVLLM := model, false
	for _, prefix := range []string{ownServerRoute, "vllm/"} {
		if len(model) >= len(prefix) && strings.EqualFold(model[:len(prefix)], prefix) {
			name, onVLLM = model[len(prefix):], true
		}
	}
	route := ownServerRoute + name
	open := rendersATemplate(route)
	for i := 0; onVLLM && !open && i < len(chatTemplates); i++ {
		maker, _, _ := strings.Cut(chatTemplates[i].family, "/")
		route = ownServerRoute + maker + "/" + name
		open = rendersATemplate(route)
	}
	return route, open
}

func chatTemplateOf(route string) (chatTemplate, bool) {
	name, own := strings.CutPrefix(strings.ToLower(route), ownServerRoute)
	name, _, _ = strings.Cut(name, ":")
	if !own || !hasThinkingTemplate(name) {
		return chatTemplate{}, false
	}
	var newest chatTemplate
	for _, template := range chatTemplates {
		if template.holdsFor(name) {
			newest = template
		}
	}
	return newest, newest.argument != "" || newest.efforts != nil
}

func rendersATemplate(route string) bool {
	template, open := chatTemplateOf(route)
	return open || template.family != "" && ChatTemplateOffSwitch(route) != ""
}

func (t chatTemplate) holdsFor(name string) bool {
	rest, ok := strings.CutPrefix(name, t.family)
	if !ok || t.major == 0 {
		return ok
	}
	version, _, _ := strings.Cut(rest, "-")
	major, minor, ok := parseVersion(strings.TrimSuffix(version, "v"))
	return ok && (major > t.major || major == t.major && minor >= t.minor)
}

func hasThinkingTemplate(name string) bool {
	maker, weights, _ := strings.Cut(name, "/")
	for _, part := range strings.Split(weights, "-") {
		switch part {
		case "thinking", "instruct", "coder", "code", "base", "embedding", "reranker":
			return false
		case "max", "plus", "flash", "turbo":
			if maker == "qwen" {
				return false
			}
		}
	}
	return maker != "google" || strings.Contains(weights, "-it")
}

// ChatTemplateSwitch returns the argument of chat_template_kwargs that turns the
// thinking of a route on and off, or "" when the route has no such argument.
func ChatTemplateSwitch(route string) string {
	template, _ := chatTemplateOf(route)
	return template.argument
}

func ChatTemplateSwitchValue(argument string, on bool) any {
	switch {
	case argument != thinkingMode:
		return on
	case on:
		return "enabled"
	default:
		return "disabled"
	}
}

// TemplateSwitchNamedBy returns the argument that turns off the thinking of the weights a name
// ends in, for a name RouteOn leaves to the rules of its vendor.
func TemplateSwitchNamedBy(model string) string {
	name := model[strings.LastIndexByte(model, '/')+1:]
	for _, form := range append([]string{name}, modelSpellings(name)...) {
		route, _ := ownServerRouteOf("vllm/" + form)
		if argument := ChatTemplateOffSwitch(route); argument != "" {
			return argument
		}
	}
	return ""
}

// ChatTemplateOffSwitch returns the argument OffChatTemplate switches off on a route:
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
