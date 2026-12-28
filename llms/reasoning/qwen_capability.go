package reasoning

import (
	"fmt"
	"regexp"
	"slices"
	"strings"
)

var qwenParameterCountName = regexp.MustCompile(`^qwen3-\d+(\.\d+)?b(-a\d+(\.\d+)?b)?$`)

var qwenDefaultThinkingName = regexp.MustCompile(`^qwen3\.[567]-`)

var qwenNextName = regexp.MustCompile(`^qwen3-next-.*-thinking$`)

var qwenVLOpenWeightName = regexp.MustCompile(`^qwen3-vl-\d+(\.\d+)?b(-a\d+(\.\d+)?b)?$`)

// QwenThinkingOffByFlag reports whether the model thinks until enable_thinking
// false asks it to stop.
func QwenThinkingOffByFlag(model string) bool {
	return qwenDefaultThinkingName.MatchString(dashScopeSpelling(model))
}

// QwenThinkingRequiresStream reports whether DashScope serves the model's
// thinking only on a streaming call.
func QwenThinkingRequiresStream(model string) bool {
	return qwenParameterCountName.MatchString(dashScopeSpelling(model))
}

func DashScopeThinkingRequiresStream(model, host string) bool {
	return ServedBy(model, host) == VendorDashScope && QwenThinkingRequiresStream(DashScopeRoute(model, host))
}

func DashScopeStreamsOnly(model, host string) bool {
	route := DashScopeRoute(model, host)
	if servedByQwenCloud(model, host) && hasGeneration(dashScopeSpelling(route), "qwen3.8-2.4t-a95b") {
		return true
	}
	return qvqStreamsOnly(route)
}

func servedByQwenCloud(model, host string) bool {
	if qwenCloudHost(host) {
		return true
	}
	route, _, _ := strings.Cut(strings.ToLower(model), "/")
	return vendorOfHost(host) == VendorUnknown && ServedBy(model, host) == VendorDashScope &&
		(route == "qwencloud" || route == "qwen_cloud")
}

func dashScopeTakesNoJSONSchema(route string) bool {
	name, ok := dashScopeRouteName(route)
	if dashScopeDeepSeekV41Flash(name) || name == "deepseek-v4-pro" {
		return false
	}
	if !ok || !strings.HasPrefix(name, "qwen") || hasGeneration(name, "qwen4-35b-a3b") {
		return true
	}
	for _, family := range []string{"qwen3.7-plus", "qwen3.7-flash", "qwen3.7-max", "qwen3.8-max", "qwen3.8-flash", "qwen4-max"} {
		if strings.HasPrefix(name, family) {
			return false
		}
	}
	major, minor, versioned := generationAfter("qwen", name)
	return !versioned || major < 3 || major == 3 && minor <= 8
}

func dashScopeDeepSeekV41Flash(name string) bool {
	if documented, inherited := InheritedModel(name); inherited {
		name = documented
	}
	return hasGeneration(name, "deepseek-v4.1-flash")
}

var dashScopeGuestJSONObject = []string{
	"kimi-k3.1-pro", "kimi-k3", "kimi-k2-thinking", "glm-5.1", "glm-5", "glm-4.7", "glm-4.6", "deepseek-v4-pro", "deepseek-v4-flash",
	"deepseek-v4.1-flash",
}

var qwenCloudGuestJSONObject = []string{
	"kimi-k3.1-pro", "kimi-k3", "glm-5.1", "glm-5", "deepseek-v4.1-flash", "deepseek-v4-pro", "deepseek-v4-flash-0731",
}

func DashScopeTakesNoJSONObject(model, host string) bool {
	route := DashScopeRoute(model, host)
	if _, routed := cutDashScopeRoute(route); !routed {
		return false
	}
	if name, ok := dashScopeRouteName(route); ok && strings.HasPrefix(name, "qwen") {
		return false
	}
	guests := dashScopeGuestJSONObject
	if servedByQwenCloud(model, host) {
		guests = qwenCloudGuestJSONObject
	}
	guest := dashScopeGuestSpelling(route)
	return !slices.ContainsFunc(guests, func(listed string) bool {
		return guest == listed || strings.HasPrefix(guest, listed+"-")
	})
}

func qwqOrQVQ(name string) bool {
	return strings.HasPrefix(name, "qwq") || strings.HasPrefix(name, "qvq")
}

func qvqStreamsOnly(route string) bool {
	name, ok := dashScopeRouteName(route)
	return ok && strings.HasPrefix(name, "qvq")
}

func cutDashScopeRoute(model string) (string, bool) {
	route, name, routed := strings.Cut(model, "/")
	if !routed || litellmRoutes[strings.ToLower(route)] != VendorDashScope {
		return model, false
	}
	return name, true
}

func DashScopeTakesEnableThinking(route string) bool {
	rest, _ := cutDashScopeRoute(strings.ToLower(route))
	return !strings.HasPrefix(rest[strings.LastIndex(rest, "/")+1:], "minimax")
}

func dashScopeRouteName(route string) (string, bool) {
	name, ok := cutDashScopeRoute(strings.ToLower(route))
	return name, ok && !strings.Contains(name, "/")
}

func DashScopeQwen4(route string) bool {
	name, ok := dashScopeRouteName(route)
	if !ok {
		return false
	}
	name = inheritedOrSelf(name)
	return hasGeneration(name, "qwen4-max") || hasGeneration(name, "qwen4-35b-a3b")
}

func dashScopeSpelling(model string) string {
	m, _ := cutDashScopeRoute(strings.ToLower(model))
	if strings.Contains(m, "/") {
		return ""
	}
	return inheritedOrSelf(documentedAlias(m))
}

// ErrThinkingRequiresStream reports thinking asked of a stream-only model
// without a stream.
type ErrThinkingRequiresStream struct{ Model string }

func (e *ErrThinkingRequiresStream) Error() string {
	return fmt.Sprintf("reasoning on model %q is available only on a streaming call", e.Model)
}

var qwenFlagThinkers = map[string]bool{
	"qwen-plus": true, "qwen-flash": true, "qwen-turbo": true,
	"qwen3-max": true, "qwen3-vl-plus": true, "qwen3-vl-flash": true,
}

// QwenThinkingEnabledByFlag reports whether DashScope leaves the model's
// thinking off until enable_thinking:true asks for it.
func QwenThinkingEnabledByFlag(model string) bool {
	return qwenFlagThinkers[dashScopeSpelling(model)]
}

func DashScopeThinkingNeedsFlag(model, host string) bool {
	route := DashScopeRoute(model, host)
	return reachesDashScope(model, host) && QwenThinkingEnabledByFlag(route) || DashScopeGuestThinkingEnabledByFlag(route)
}

func reachesDashScope(model, host string) bool {
	return ServedBy(model, host) == VendorDashScope || bareOnPrivateHost(model, host)
}

// DashScopeGuestThinkingEnabledByFlag reports whether a guest model DashScope
// serves leaves its thinking off until enable_thinking:true asks for it.
func DashScopeGuestThinkingEnabledByFlag(model string) bool {
	guest := dashScopeGuestRoute(model)
	return guest == "kimi-k2.6" || guest == "kimi-k2.5"
}

var dashScopeGuestBudget = []string{
	"glm-5.2", "glm-5.1", "glm-4.7", "glm-4.6", "glm-4.5",
	"kimi-k2.5", "kimi-k2.6", "kimi-k2.7-code", "kimi-k2-thinking",
}

var dashScopeDeepSeekBudget = []string{"deepseek-v4-pro", "deepseek-v4-flash", "deepseek-v4-flash-0731"}

var qwenCloudDeepSeekBudget = []string{"deepseek-v4-pro-0813", "deepseek-v4-pro", "deepseek-v4-flash-0731"}

func DashScopeGuestEffort(route, effort string) string {
	rest, ok := cutDashScopeRoute(strings.ToLower(route))
	switch {
	case dashScopeSpelling(route) == "qwen3.6-flash" && effort == "max":
		return "xhigh"
	case !ok:
		return effort
	case dashScopeGuestRoute(route) == "kimi/kimi-k3" || strings.HasPrefix(dashScopeGuestRoute(route), "kimi/kimi-k3.1-pro"):
		return "max"
	case strings.HasPrefix(rest, "deepseek-v4") && effort == "minimal":
		return "low"
	case dashScopeGuestSpelling(route) == "glm-5.1" && effort == "max":
		return "xhigh"
	}
	return effort
}

func dashScopeGuestRoute(model string) string {
	rest, ok := cutDashScopeRoute(strings.ToLower(model))
	if !ok {
		return ""
	}
	slash := strings.LastIndex(rest, "/") + 1
	return rest[:slash] + inheritedOrSelf(rest[slash:])
}

func dashScopeDeepSeekV3(model string) bool {
	guest := dashScopeGuestSpelling(model)
	return hasGeneration(guest, "deepseek-v3.1") || hasGeneration(guest, "deepseek-v3.2")
}

func dashScopeGuestSpelling(model string) string {
	rest, ok := cutDashScopeRoute(strings.ToLower(model))
	rest = strings.TrimPrefix(rest, "kimi/")
	if !ok || strings.Contains(rest, "/") {
		return ""
	}
	return inheritedOrSelf(rest)
}

// DashScopeRoute returns the name the rules read for a model sent to host: a
// name sent to a DashScope host or through a LiteLLM route to one (Model Studio
// or QwenCloud) reads as its dashscope/ route, and so does the bare name of a
// Qwen 4 on a private host, which a gateway passes on.
func DashScopeRoute(model, host string) string {
	name, routed := cutDashScopeRoute(model)
	switch {
	case ServedBy(model, host) == VendorDashScope:
		return "dashscope/" + name
	case routed:
		return name
	case bareOnPrivateHost(model, host):
		if route := "dashscope/" + TrimCompatibleRoute(model); DashScopeQwen4(route) {
			return route
		}
	}
	if onPrivateHost(model, host) {
		return openWeightsName(model)
	}
	return model
}

// DashScopeTakesNoTopK reports whether DashScope serves the model from a family
// that takes no top_k.
func DashScopeTakesNoTopK(model string) bool {
	rest, ok := cutDashScopeRoute(strings.ToLower(model))
	name := rest[strings.LastIndex(rest, "/")+1:]
	return ok && (strings.HasPrefix(name, "deepseek") || strings.HasPrefix(name, "kimi-") ||
		strings.HasPrefix(name, "moonshot-kimi") || strings.HasPrefix(name, "minimax-")) || dashScopeGLM53(model)
}

func DashScopeTakesNoRepetitionPenalty(model string) bool {
	return dashScopeGLM53(model) || strings.HasPrefix(dashScopeGuestSpelling(model), "kimi-")
}

func dashScopeGLM53(model string) bool {
	guest := dashScopeGuestSpelling(model)
	return hasGeneration(guest, "glm-5.3") || hasGeneration(guest, "glm-5.4")
}

// DashScopeTakesThinkingBudget reports whether Model Studio caps the model's
// thinking by a token budget.
func DashScopeTakesThinkingBudget(model string) bool {
	if guest := dashScopeGuestSpelling(model); guest != "" {
		if guest == "glm-5" || slices.Contains(dashScopeDeepSeekBudget, guest) {
			return true
		}
		for _, generation := range dashScopeGuestBudget {
			if hasGeneration(guest, generation) {
				return true
			}
		}
	}
	m := dashScopeSpelling(model)
	if m == "" {
		return false
	}
	return qwenDefaultThinkingName.MatchString(m) ||
		qwenParameterCountName.MatchString(m) ||
		qwenNextName.MatchString(m) ||
		qwenVLOpenWeightName.MatchString(m) ||
		qwenFlagThinkers[m] ||
		hasGeneration(m, "qwen3.8") || DashScopeQwen4(model)
}

func DashScopeThinkingBudget(model, host string) (takes, sharesAnswerLimit bool) {
	if !reachesDashScope(model, host) {
		return false, false
	}
	route := DashScopeRoute(model, host)
	if guest := dashScopeGuestSpelling(route); servedByQwenCloud(model, host) && strings.HasPrefix(guest, "deepseek") {
		listed := slices.Contains(qwenCloudDeepSeekBudget, guest)
		return listed, listed
	}
	return DashScopeTakesThinkingBudget(route), DashScopeBudgetSharesAnswerLimit(route)
}

// DashScopeBudgetSharesAnswerLimit reports whether the model's thinking budget
// counts against max_tokens together with the answer on Model Studio;
// DashScopeThinkingBudget answers for a host.
func DashScopeBudgetSharesAnswerLimit(model string) bool {
	return DashScopeQwen4(model) || slices.Contains(dashScopeDeepSeekBudget, dashScopeGuestSpelling(model))
}
