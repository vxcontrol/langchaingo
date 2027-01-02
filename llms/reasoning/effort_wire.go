package reasoning

import (
	"fmt"
	"slices"
	"strconv"
	"strings"
)

// RejectsPenalties reports whether frequency_penalty and presence_penalty
// must stay off the wire.
func RejectsPenalties(model string) bool {
	for _, form := range modelSpellings(model) {
		if strings.HasPrefix(form, "grok") || strings.HasPrefix(form, "deepseek") {
			return true
		}
	}
	return false
}

// deepSeekAPIModels mirrors the model names DeepSeek's own API serves, as its
// Models & Pricing page lists them.
var deepSeekAPIModels = []string{"deepseek-flash", "deepseek-v4-pro", "deepseek-v4-flash", "deepseek-v4-flash-vision-exp"}

func RejectsForcedToolChoiceWhileThinking(model, host string, named bool) bool {
	if ServedByDeepSeek(model, host) {
		return true
	}
	if ServedBy(model, host) == VendorDashScope {
		name, _ := dashScopeRouteName(DashScopeRoute(model, host))
		return named && !dashScopeDeepSeekV41Flash(name) || strings.HasPrefix(name, "qwen") || qwqOrQVQ(name)
	}
	if !servedByMoonshot(model, host) {
		return false
	}
	for _, form := range modelSpellings(model) {
		if strings.HasPrefix(form, "kimi-") {
			return named
		}
	}
	return false
}

func RejectsRequiredToolChoice(model, host string) bool {
	if !servedByMoonshot(model, host) {
		return false
	}
	for _, form := range modelSpellings(model) {
		if hasGeneration(form, "kimi-k2.6") || hasGeneration(form, "kimi-k2.7-code") {
			return true
		}
	}
	return false
}

func servedByMoonshot(model, host string) bool {
	return ServedBy(model, host) == VendorMoonshot
}

type ErrStopWordsUnsupported struct{ Model string }

func (e *ErrStopWordsUnsupported) Error() string {
	return fmt.Sprintf("model %q refuses stop sequences, which bound the answer, so the request cannot go out as asked", e.Model)
}

func RejectsStop(model string) bool {
	if GrokFamily(model) && IsReasoningModel(model) {
		return true
	}
	for _, form := range modelSpellings(model) {
		if form == "o3" || strings.HasPrefix(form, "o3-20") || form == "o4-mini" || strings.HasPrefix(form, "o4-mini-20") ||
			openAIReasoningGPT(form) {
			return true
		}
	}
	return false
}

func GrokFamily(model string) bool {
	for _, form := range modelSpellings(model) {
		if strings.HasPrefix(form, "grok-") {
			return true
		}
	}
	return false
}

func ServedByZAI(model, host string) bool {
	return ServedBy(model, host) == VendorZAI && namesFamily(model, "glm-")
}

func ServedByDeepSeek(model, host string) bool {
	return ServedBy(model, host) == VendorDeepSeek &&
		onDeepSeekAPI(strings.TrimPrefix(strings.ToLower(model), "deepseek/"))
}

func DeepSeekOnMiniMax(model, host string) bool {
	return ServedBy(model, host) == VendorMiniMax && namesFamily(model, "deepseek-")
}

func SamplesAsDeepSeek(model, host string) bool {
	return ServedByDeepSeek(model, host) || DeepSeekOnMiniMax(model, host)
}

func DeepSeekTakesTopPWhileThinking(model string) bool {
	return !slices.Contains(modelSpellings(model), "deepseek-v4-pro")
}

func namesFamily(model, prefix string) bool {
	for _, form := range modelSpellings(model) {
		if strings.HasPrefix(form, prefix) {
			return true
		}
	}
	return false
}

func onDeepSeekAPI(name string) bool {
	if _, inherited := inheritLine(name); inherited {
		return strings.HasPrefix(name, "deepseek-v")
	}
	return slices.Contains(deepSeekAPIModels, inheritedOrSelf(name))
}

// RejectsTopK reports whether top_k must stay off the wire.
func RejectsTopK(model string) bool {
	return openAIProperName(model)
}

// RefusedChatFields lists the Chat Completions fields the host answers with an
// error on this model, whatever its published schema declares.
func RefusedChatFields(model, host string) []string {
	if host == geminiAPIHost {
		return []string{"top_k", "min_p", "repetition_penalty", "frequency_penalty", "seed", "logprobs"}
	}
	switch ServedBy(model, host) { //nolint:exhaustive // the other hosts take or ignore what the door sends
	case VendorMistral:
		switch {
		case namesFamily(model, "zai-glm"), namesFamily(model, "glm-"):
			return []string{"min_p", "repetition_penalty"}
		case namesFamily(model, "mistral-5-"):
			return []string{
				"top_k", "min_p", "repetition_penalty", "logprobs", "temperature", "top_p", "frequency_penalty", "presence_penalty",
			}
		}
		return []string{"top_k", "min_p", "repetition_penalty", "logprobs"}
	case VendorZAI:
		return []string{"frequency_penalty", "presence_penalty", "seed"}
	}
	return nil
}

func TakesNoTopK(model, host string) bool {
	return ServedBy(model, host) == VendorMiniMax && namesMiniMax(model, "minimax-")
}

func TakesNoResponseFormat(model, host string) bool {
	return DeepSeekOnMiniMax(model, host) ||
		ServedBy(model, host) == VendorMiniMax && namesMiniMax(model, "minimax-m") && !miniMaxTakesJSONObject(model, host)
}

func miniMaxTakesJSONObject(model, host string) bool {
	return host != "api-us.minimax.io" && slices.ContainsFunc(modelSpellings(model), func(form string) bool {
		return hasGeneration(form, "minimax-m4") && !strings.Contains(form, "-highspeed")
	})
}

func namesMiniMax(model, family string) bool {
	return strings.HasPrefix(strings.TrimPrefix(strings.ToLower(model), "minimax/"), family)
}

// RejectsRepetitionPenalty reports whether repetition_penalty must stay off the wire.
func RejectsRepetitionPenalty(model string) bool {
	return openAIProperName(model)
}

// openAIProperName reports whether the name belongs to OpenAI's own catalogue
// rather than to another vendor this door serves.
func openAIProperName(model string) bool {
	for _, form := range modelSpellings(model) {
		if strings.HasPrefix(form, "gpt-oss") {
			return false
		}
		if strings.HasPrefix(form, "gpt-") || strings.HasPrefix(form, "chatgpt-") ||
			strings.HasPrefix(form, "o1") || strings.HasPrefix(form, "o3") ||
			strings.HasPrefix(form, "o4-") {
			return true
		}
	}
	return false
}

// RejectsSamplingWhileThinking reports whether a thinking request must travel
// without the caller's temperature and top_p.
func RejectsSamplingWhileThinking(model string) bool {
	return openAIProperName(model) && OpenAIReasoningCapsFor(model).Known
}

// FixesSampling reports whether the host runs the model on fixed temperature,
// top_p and penalties, so any value the caller sets for them stays off the wire.
func FixesSampling(model, host string) bool {
	switch vendor := ServedBy(model, host); {
	case vendor == VendorMoonshot, bareOnPrivateHost(model, host):
		for _, form := range modelSpellings(model) {
			if hasGeneration(form, "kimi-k3") || hasGeneration(form, "kimi-k2.6") ||
				hasGeneration(form, "kimi-k2.7-code") {
				return true
			}
		}
	case vendor == VendorDashScope:
		return hasGeneration(dashScopeGuestSpelling(DashScopeRoute(model, host)), "kimi-k3")
	case vendor == VendorMiniMax:
		for _, form := range modelSpellings(model) {
			if hasGeneration(form, "minimax-m3") || hasGeneration(form, "minimax-m4") {
				return true
			}
		}
	}
	return false
}

// FixedTemperature returns the temperature a model FixesSampling names runs at.
func FixedTemperature(model string, thinking bool) float64 {
	if !thinking && slices.ContainsFunc(modelSpellings(model), func(form string) bool { return hasGeneration(form, "kimi-k2.6") }) {
		return 0.6
	}
	return 1
}

func TakesNoJSONSchema(model, host string) bool {
	switch ServedBy(model, host) {
	case VendorDeepSeek:
		return namesFamily(model, "deepseek-")
	case VendorZAI:
		return namesFamily(model, "glm-")
	case VendorMiniMax:
		return miniMaxTakesJSONObject(model, host)
	case VendorDashScope:
		return dashScopeTakesNoJSONSchema(DashScopeRoute(model, host))
	default:
		return false
	}
}

func TakesNoJSONObject(model string) bool {
	return isClaudeModel(model)
}

// RejectsMinP reports whether min_p must stay off the wire.
func RejectsMinP(model string) bool {
	return isClaudeModel(model) || openAIProperName(model)
}

// ReplaysReasoningOnEveryTurn reports whether reasoning_content goes back on every
// earlier assistant turn, not only on the turns that called a tool.
func ReplaysReasoningOnEveryTurn(model string) bool {
	for _, form := range modelSpellings(model) {
		if strings.HasPrefix(form, "deepseek") || strings.HasPrefix(form, "kimi-") || strings.HasPrefix(form, "glm-") ||
			strings.HasPrefix(form, "qwen") || miniMaxReplaysReasoningContent(form) {
			return true
		}
	}
	return false
}

// NeedsReasoningOnToolTurns reports whether an earlier turn that called a tool must
// carry a reasoning_content. A thinking Kimi answers 400 to a turn without one and
// takes an empty string for none.
func NeedsReasoningOnToolTurns(model string) bool {
	for _, form := range modelSpellings(model) {
		if strings.HasPrefix(form, "kimi-") {
			return true
		}
	}
	return false
}

// ReplaysEmptyReasoning reports whether an earlier assistant turn with no reasoning
// to give back still carries reasoning_content, as an empty string. In thinking
// mode DeepSeek refuses (400) an assistant turn after the last user message that
// lacks the field, unless the turn's tool call ID is one DeepSeek issued, whose
// reasoning it then restores on its side. Its own thinking turns can come back
// with an empty reasoning, and a caller may rewrite the IDs or build the turn.
// The empty string stops that restore, so a caller that drops the reasoning of
// such a turn loses it; before the last user message DeepSeek restores nothing.
func ReplaysEmptyReasoning(model string) bool {
	for _, form := range modelSpellings(model) {
		if strings.HasPrefix(form, "deepseek-") {
			return true
		}
	}
	return false
}

// ReplaysThinkingInContent reports, for a model Mistral serves, whether its
// earlier assistant turns take their reasoning back, which they take only as a
// thinking chunk at the head of content, on every turn.
func ReplaysThinkingInContent(model string) bool {
	if !ServedByMistral(model) {
		return false
	}
	for _, form := range modelSpellings(model) {
		if mistralWithoutReasoning(form) {
			return false
		}
	}
	return true
}

func ReplaysReasoningInThinkTags(model string) bool {
	for _, form := range modelSpellings(model) {
		if hasGeneration(form, "minimax-m2") {
			return true
		}
	}
	return false
}

func miniMaxReplaysReasoningContent(form string) bool {
	return hasGeneration(form, "minimax-m3") || hasGeneration(form, "minimax-m4")
}

// UsesLegacyMaxTokens reports whether the output limit must travel as
// max_tokens rather than max_completion_tokens.
func UsesLegacyMaxTokens(model, host string) bool {
	switch ServedBy(model, host) { //nolint:exhaustive // the name decides for the other vendors
	case VendorMistral:
		return true
	case VendorZAI:
		if namesFamily(model, "glm-") {
			return true
		}
	case VendorDashScope:
		if namesFamily(model, "glm-") || namesFamily(model, "kimi-") {
			return true
		}
	}
	for _, form := range modelSpellings(model) {
		if strings.HasPrefix(form, "grok") ||
			strings.HasPrefix(form, "qwen") ||
			strings.HasPrefix(form, "qwq") ||
			strings.HasPrefix(form, "qvq") ||
			strings.HasPrefix(form, "deepseek") {
			return true
		}
	}
	return false
}

// AcceptsEffortWire reports whether the model's OpenAI-compatible door takes the
// reasoning_effort field. A door that refuses it fails the whole request, so such
// a model also has no way to spell "off": the disable token rides on this field.
func AcceptsEffortWire(model string) bool {
	if template, ok := chatTemplateOf(model); ok {
		return len(template.efforts) > 0
	}
	if DashScopeQwen4(model) || reasonsOnOpenRouter(model) {
		return true
	}
	for _, form := range modelSpellings(model) {
		if hasGeneration(form, "qwen3.8") || withoutTag(form) == "qwen3.6-flash" {
			return true
		}
		if strings.HasPrefix(form, "qwen") || strings.HasPrefix(form, "qwq") || strings.HasPrefix(form, "qvq") {
			return false
		}
		if strings.HasPrefix(form, "gpt-3.5") || strings.HasPrefix(form, "gpt-4") {
			return false
		}
		if mistralWithoutReasoning(form) || strings.HasPrefix(form, "ministral-") {
			return false
		}
		if thinksBySwitchOnly(model, form) {
			return false
		}
		if form == "grok-build-latest" {
			return true
		}
		if strings.HasPrefix(form, "grok-code-fast") ||
			strings.HasPrefix(form, "grok-build") ||
			strings.HasPrefix(form, "grok-4.20") {
			return false
		}
	}
	return true
}

// TakesNoThinkingDepth reports whether the model's own door takes neither a
// thinking budget nor an effort level.
func TakesNoThinkingDepth(model string) bool {
	return RefusesThinkingBudget(model) ||
		IsReasoningModel(model) && !AcceptsEffortWire(model) && !DashScopeTakesThinkingBudget(model)
}

// RefusesThinkingBudget reports a model whose vendor documents a switch for its
// thinking and no depth. The other models that TakesNoThinkingDepth get the call
// without the budget and a warning.
func RefusesThinkingBudget(model string) bool {
	if OnOpenRouter(model) || DashScopeTakesThinkingBudget(model) {
		return false
	}
	return slices.ContainsFunc(modelSpellings(model), func(form string) bool {
		return thinksBySwitchOnly(model, form)
	})
}

// ErrThinkingBudgetUnsupported reports a thinking budget asked of a model that
// RefusesThinkingBudget.
type ErrThinkingBudgetUnsupported struct{ Model string }

func (e *ErrThinkingBudgetUnsupported) Error() string {
	return fmt.Sprintf("model %q takes no thinking budget or effort level; leave the budget unset", e.Model)
}

func thinksBySwitchOnly(model, form string) bool {
	return hasGeneration(form, "kimi-k2") || glmBeforeEffortField(model, form) ||
		strings.HasPrefix(form, "minimax-m") && !miniMaxTunesEffort(form)
}

func glmBeforeEffortField(model, form string) bool {
	if ServedByMistral(model) {
		return false
	}
	major, minor, ok := generationAfter("glm-", form)
	if !ok {
		return false
	}
	firstMinor := 2
	if dashScopeGuestSpelling(model) != "" {
		firstMinor = 1
	}
	return major < 5 || major == 5 && minor < firstMinor
}

func generationAfter(prefix, form string) (major, minor int, ok bool) {
	rest, found := strings.CutPrefix(form, prefix)
	if !found {
		return 0, 0, false
	}
	major, rest, ok = leadingNumber(rest)
	if !ok {
		return 0, 0, false
	}
	after, dotted := strings.CutPrefix(rest, ".")
	if dotted {
		minor, _, _ = leadingNumber(after)
	}
	return major, minor, dotted || major < 10
}

func leadingNumber(s string) (n int, rest string, ok bool) {
	end := 0
	for end < len(s) && isDigit(s[end]) {
		end++
	}
	if end == 0 {
		return 0, s, false
	}
	n, err := strconv.Atoi(s[:end])
	return n, s[end:], err == nil
}

// EffortToolsRule reports what to do with reasoning_effort when function tools
// ride on the same request.
type EffortToolsRule int

const (
	EffortToolsFree EffortToolsRule = iota
	EffortToolsOmit
	EffortToolsDisable
)

type ErrEffortWithTools struct {
	Model  string
	Effort string
}

func (e *ErrEffortWithTools) Error() string {
	return fmt.Sprintf(
		"model %q rejects reasoning effort %q on a request carrying function tools; "+
			"the vendor serves this combination on the responses API only",
		e.Model, e.Effort)
}

// MovesToolsToResponses reports a LiteLLM route that takes function tools with
// thinking on chat completions and calls the responses API itself.
func MovesToolsToResponses(model, host string) bool {
	route, _, routed := strings.Cut(strings.ToLower(model), "/")
	return routed && (route == "openai" || route == "azure") && !PublicProviderHost(host)
}

// RefusesEffortWithTools reports a host whose Chat Completions is known to answer
// an effort beside function tools with an error; a private host may be a gateway
// that serves the pair. Where openai.ServesResponses holds, the door serves it too.
func RefusesEffortWithTools(model, host string) bool {
	return PublicProviderHost(host) && EffortWithTools(RouteOn(model, host)) != EffortToolsFree
}

// EffortWithTools reports the rule for a model. A model outside every listed line stays free.
func EffortWithTools(model string) EffortToolsRule {
	if OnOpenRouter(model) {
		return EffortToolsFree
	}
	for _, form := range modelSpellings(model) {
		if hasGeneration(form, "gpt-5.6") || hasGeneration(form, "gpt-6-sol") || hasGeneration(form, "gpt-6-luna") {
			return EffortToolsDisable
		}
		if hasGeneration(form, "gpt-5.4") || hasGeneration(form, "gpt-5.5") {
			return EffortToolsOmit
		}
	}
	return EffortToolsFree
}
