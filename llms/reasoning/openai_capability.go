package reasoning

import (
	"fmt"
	"slices"
	"strings"
)

// openAIEffortRank orders OpenAI reasoning efforts so a requested effort can be
// clamped to a model's ceiling. It does not include "none", which is the disable
// token handled by ResolveOff, not an effort level.
var openAIEffortRank = map[string]int{
	"minimal": 1,
	"low":     2,
	"medium":  3,
	"high":    4,
	"xhigh":   5,
	"max":     6,
}

// OpenAIReasoningCaps is a best-effort static projection of which reasoning
// efforts a model reachable on an OpenAI-compatible door accepts, so callers avoid
// sending a value the API would reject with a 400. It asserts only documented, non-default constraints; a
// model outside every listed line returns Known=false and is sent as requested.
type OpenAIReasoningCaps struct {
	// Known reports whether the model was explicitly classified.
	Known bool
	// CanDisable reports whether the model accepts reasoning_effort "none".
	CanDisable bool
	// Efforts are the accepted effort levels in ascending order, excluding "none";
	// nil when unknown.
	Efforts []string
}

// ClampEffort moves a requested effort to one the model accepts: above the
// ceiling drops to the ceiling, below the floor rises to the floor, and anything
// the set does not list steps down to the nearest level it does. Unknown models
// and efforts outside the scale are returned unchanged.
func (c OpenAIReasoningCaps) ClampEffort(effort string) string {
	want, ranked := openAIEffortRank[effort]
	if !c.Known || !ranked || len(c.Efforts) == 0 {
		return effort
	}
	if slices.Contains(c.Efforts, effort) {
		return effort
	}

	accepted := c.Efforts[0]
	for _, level := range c.Efforts {
		if openAIEffortRank[level] <= want {
			accepted = level
		}
	}
	return accepted
}

// OpenAIReasoningCapsFor classifies a reasoning model by the effort set its
// generation accepts on the Responses API; OpenAIChatEffort lowers what Chat
// Completions refuses. An unlisted version of a listed line answers as the
// release it follows; a model outside every line returns Known=false and the API
// arbitrates.
func OpenAIReasoningCapsFor(model string) OpenAIReasoningCaps {
	if caps := dashScopeGuestReasoningCaps(model); caps.Known {
		return caps
	}
	if template, ok := chatTemplateOf(model); ok {
		return OpenAIReasoningCaps{
			Known: len(template.efforts) > 0, CanDisable: template.argument != "", Efforts: slices.Clone(template.efforts),
		}
	}
	for _, form := range modelSpellings(model) {
		if caps := openAICapsForForm(form); caps.Known {
			return caps
		}
	}
	return OpenAIReasoningCaps{Known: false}
}

func dashScopeGuestReasoningCaps(model string) OpenAIReasoningCaps {
	route := dashScopeGuestRoute(model)
	if route == "" || strings.HasPrefix(route, "kimi/") {
		return OpenAIReasoningCaps{}
	}
	if hasGeneration(route, "kimi-k3.1-pro") {
		return OpenAIReasoningCaps{Known: true, CanDisable: true, Efforts: []string{"low", "medium", "high", "max"}}
	}
	if hasGeneration(route, "kimi-k3") {
		return OpenAIReasoningCaps{Known: true, CanDisable: true, Efforts: []string{"low", "high", "max"}}
	}
	return OpenAIReasoningCaps{}
}

// OpenAIChatEffort lowers an effort the model takes only on the Responses API to
// the highest one its Chat Completions endpoint accepts.
func OpenAIChatEffort(model, effort string) string {
	if effort != "max" || OnOpenRouter(model) {
		return effort
	}
	for _, form := range modelSpellings(model) {
		if strings.HasPrefix(form, "gpt-") && slices.Contains(openAICapsForForm(form).Efforts, "max") {
			return "xhigh"
		}
	}
	return effort
}

func openAIChatVariant(m string) bool {
	return strings.HasPrefix(m, "gpt-") && strings.Contains(m, "-chat")
}

func openAICapsForForm(m string) OpenAIReasoningCaps {
	if openAIChatVariant(m) {
		return OpenAIReasoningCaps{Known: false}
	}
	switch {
	case strings.HasPrefix(m, "gpt-oss"):
		caps := gptOssCaps
		caps.Efforts = GptOssEfforts()
		return caps
	case openAIProVariant(m):
		if openAIXHighCeiling(m) {
			return OpenAIReasoningCaps{Known: true, CanDisable: false, Efforts: []string{"medium", "high", "xhigh"}}
		}
		return OpenAIReasoningCaps{Known: true, CanDisable: false, Efforts: []string{"high"}}
	case openAIMandatoryReasoning(m):
		return OpenAIReasoningCaps{Known: true, CanDisable: false, Efforts: []string{"low", "medium", "high"}}
	case openAIGPT5Base(m):
		return OpenAIReasoningCaps{Known: true, CanDisable: false, Efforts: []string{"minimal", "low", "medium", "high"}}
	case hasGeneration(m, "gpt-5.1"):
		return OpenAIReasoningCaps{Known: true, CanDisable: true, Efforts: []string{"low", "medium", "high"}}
	case hasGeneration(m, "gpt-6-astra"), hasGeneration(m, "gpt-6.1-sol"), openAIGPT62Or63(m):
		return OpenAIReasoningCaps{
			Known: true, CanDisable: false, Efforts: []string{"low", "medium", "high", "xhigh", "max"},
		}
	case hasGeneration(m, "gpt-6-sol"), hasGeneration(m, "gpt-6-luna"), hasGeneration(m, "gpt-6.1-terra"), openAIGPT56(m):
		return OpenAIReasoningCaps{
			Known: true, CanDisable: true, Efforts: []string{"low", "medium", "high", "xhigh", "max"},
		}
	case openAIXHighCeiling(m):
		return OpenAIReasoningCaps{Known: true, CanDisable: true, Efforts: []string{"low", "medium", "high", "xhigh"}}
	case hasGeneration(m, "grok-4.6") || hasGeneration(m, "grok-4.7"):
		return OpenAIReasoningCaps{Known: true, CanDisable: false, Efforts: []string{"low", "medium", "high", "xhigh"}}
	case hasGeneration(m, "grok-4.5") || m == "grok-build-latest" || IsMistralLarge4(m):
		return OpenAIReasoningCaps{Known: true, CanDisable: false, Efforts: []string{"low", "medium", "high"}}
	case hasGeneration(m, "grok-4.3"):
		return OpenAIReasoningCaps{Known: true, CanDisable: true, Efforts: []string{"low", "medium", "high"}}
	case miniMaxTunesEffort(m), hasGeneration(m, "kimi-k3.2-flash"):
		return OpenAIReasoningCaps{Known: true, CanDisable: false, Efforts: []string{"low", "medium", "high", "xhigh", "max"}}
	case nonOpenAILowHighMax(m):
		return OpenAIReasoningCaps{Known: true, CanDisable: false, Efforts: []string{"low", "high", "max"}}
	case mistralReasons(m):
		return MistralReasoningCaps()
	default:
		return OpenAIReasoningCaps{Known: false}
	}
}

func openAIProVariant(m string) bool {
	return hasGeneration(m, "gpt-5") && slices.Contains(strings.Split(untagged(m), "-"), "pro")
}

var gpt5Products = []string{"chat", "codex", "search", "image"}

func openAIGPT5Base(m string) bool {
	name, ok := strings.CutPrefix(untagged(m)+"-", "gpt-5-")
	return ok && !slices.ContainsFunc(strings.Split(name, "-"), func(word string) bool {
		return slices.Contains(gpt5Products, word)
	})
}

func nonOpenAILowHighMax(m string) bool {
	return hasGeneration(m, "kimi-k3") || hasGeneration(m, "glm-5.3") || hasGeneration(m, "glm-5-3") ||
		hasGeneration(m, "glm-5.4") || hasGeneration(m, "glm-5-4") || strings.HasPrefix(m, "mistral-5-")
}

func miniMaxTunesEffort(m string) bool {
	return hasGeneration(m, "minimax-m3.1-flash") || hasGeneration(m, "minimax-m4")
}

func openAIGPT56(m string) bool {
	return hasGeneration(m, "gpt-5.6") && !hasGeneration(m, "gpt-5.6-cyber")
}

func openAIReasoningGPT(m string) bool {
	return strings.HasPrefix(m, "gpt-") && !strings.HasPrefix(m, "gpt-oss") && openAICapsForForm(m).Known
}

func openAIGPT62Or63(m string) bool {
	return hasGeneration(m, "gpt-6.2-sol") || hasGeneration(m, "gpt-6.2-astra") || hasGeneration(m, "gpt-6.2-cyber") ||
		hasGeneration(m, "gpt-6.3-astra")
}

func openAIXHighCeiling(m string) bool {
	for _, generation := range []string{"gpt-5.2", "gpt-5.4", "gpt-5.5", "gpt-5.6"} {
		if hasGeneration(m, generation) {
			return true
		}
	}
	return false
}

// OpenAIThinkingOptIn reports the generations that reason only when an effort
// asks them to.
func OpenAIThinkingOptIn(model string) bool {
	for _, form := range modelSpellings(model) {
		if openAIProVariant(form) {
			continue
		}
		for _, generation := range []string{"gpt-5.1", "gpt-5.2", "gpt-5.4"} {
			if hasGeneration(form, generation) {
				return true
			}
		}
	}
	return false
}

// OpenAIDisableEffort turns thinking off on the wire. It is not llms.ReasoningNone,
// which is the empty string and instead omits the field.
const OpenAIDisableEffort = "none"

func OpenAIRejectsN(model string) bool {
	return slices.ContainsFunc(modelSpellings(model), openAIGPT62Or63)
}

// ChatToolsUnsupported reports whether OpenAI serves the model's function tools
// on the Responses API only.
func ChatToolsUnsupported(model string) bool {
	for _, form := range modelSpellings(model) {
		if hasGeneration(form, "gpt-6-astra") || hasGeneration(form, "gpt-6.1-sol") ||
			hasGeneration(form, "gpt-6.1-terra") || openAIGPT62Or63(form) {
			return true
		}
	}
	return false
}

// ChatRefusesTools is ChatToolsUnsupported on one host and in one thinking mode.
func ChatRefusesTools(model, host string, mode ThinkingMode) bool {
	return ChatToolsUnsupported(model) &&
		(!AzureHost(host) || mode != ThinkingOff || !OpenAIReasoningCapsFor(model).CanDisable)
}

// TakesResponses reports whether a call goes to the Responses API of its host,
// OpenAI's own or Azure's v1, rather than to Chat Completions; effort is the
// level the call asks for, or "".
func TakesResponses(model, host string, tools bool, mode ThinkingMode, effort string) bool {
	switch {
	case !OpenAIHost(host) && !AzureHost(host):
		return false
	case ChatCompletionsUnsupported(model):
		return true
	case !tools:
		return OpenAIChatEffort(model, effort) != effort
	case ChatRefusesTools(model, host, mode):
		return true
	case mode == ThinkingOff, EffortWithTools(model) == EffortToolsFree:
		return false
	}
	return mode != ThinkingDefault || OpenAIHost(host) && !OpenAIThinkingOptIn(model)
}

// DaybreakProgram returns the access_programs.cyber OpenAI takes for the model,
// or "" when the organization's approval, Daybreak Red or Blue, does not cover it.
func DaybreakProgram(model string, red bool) string {
	for _, form := range modelSpellings(model) {
		switch {
		case !listedRelease(form) && form != "gpt-5.5-cyber-preview":
		case strings.Contains(form, "-cyber"):
			if red {
				return "daybreak_red"
			}
		case openAIGPT56(form), hasGeneration(form, "gpt-6-sol"), hasGeneration(form, "gpt-6-luna"),
			red && (hasGeneration(form, "gpt-6-astra") || hasGeneration(form, "gpt-6.1-sol") ||
				hasGeneration(form, "gpt-6.1-terra") || openAIGPT62Or63(form)):
			return "daybreak_blue"
		}
	}
	return ""
}

func TakesPromptCacheOptions(model string) bool {
	major, minor, ok := generationAfter("gpt-", documentedAlias(routedName(model)))
	return ok && (major > 5 || major == 5 && minor >= 6)
}

func ChatCompletionsUnsupported(model string) bool {
	for _, form := range modelSpellings(model) {
		if openAIProVariant(form) {
			return true
		}
		for _, family := range []string{
			"gpt-5-codex", "gpt-5.1-codex", "gpt-5.2-codex", "gpt-5.3-codex",
			"gpt-5.6-cyber", "gpt-6.2-cyber", "gpt-daybreak-red", "gpt-daybreak-blue",
		} {
			if hasGeneration(form, family) {
				return true
			}
		}
	}
	return false
}

// ErrChatToolsUnsupported reports a request that carries function tools for a
// model whose chat completions endpoint does not serve them.
type ErrChatToolsUnsupported struct {
	Model string
}

func (e *ErrChatToolsUnsupported) Error() string {
	return fmt.Sprintf(
		"model %q carries function tools on chat completions, where the vendor does not serve them; "+
			"the responses API is the only door for tools on this model",
		e.Model)
}

// ReportedCaps is the effort set a vendor's model API reports for a model, ordered
// for ClampEffort; "none" is the disable token, not an effort.
func ReportedCaps(efforts []string) OpenAIReasoningCaps {
	levels := slices.DeleteFunc(slices.Clone(efforts), func(level string) bool { return level == OpenAIDisableEffort })
	slices.SortStableFunc(levels, func(a, b string) int { return openAIEffortRank[a] - openAIEffortRank[b] })
	return OpenAIReasoningCaps{Known: true, CanDisable: slices.Contains(efforts, OpenAIDisableEffort), Efforts: levels}
}

// MistralReasoningCaps is what Mistral's own API takes from a reasoning model other than Large 4.
func MistralReasoningCaps() OpenAIReasoningCaps {
	return OpenAIReasoningCaps{Known: true, CanDisable: true, Efforts: []string{"high"}}
}
