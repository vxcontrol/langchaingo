package llms

import (
	"cmp"
	"slices"
	"strings"
	"sync"

	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

// ReasoningSupport describes which reasoning controls a model accepts, as a HINT
// for building a UI. It is a best-effort static projection, never authoritative:
// an unrecognized model returns Known=false so the UI shows all controls and the
// provider API (an HTTP 400) is the ultimate arbiter. The table asserts only
// KNOWN facts; it never fabricates a capability it cannot back — unknown effort
// tiers and default state are left nil rather than guessed.
type ReasoningSupport struct {
	// Supported reports whether the model reasons at all.
	Supported bool
	// Known reports whether this model is explicitly classified. When false, the
	// remaining fields are best-effort and the UI should offer all controls.
	Known bool
	// CannotDisable is set only for models KNOWN to reject disabling
	// (always-on Claude such as Fable 5, and OpenAI o-series). When false,
	// disabling may still fail at the API for an unclassified model.
	CannotDisable bool
	// RejectsSampling is set for models that reject temperature/top_p while thinking.
	RejectsSampling bool
	// Efforts are the effort tiers worth offering; empty both when the model is
	// unknown and when it takes none, so read Mechanism before offering a control.
	Efforts []ReasoningEffort
	// Mechanism reports whether the model takes an effort level, a token budget
	// or either; ReasoningMechanismUnknown when unclassified.
	Mechanism ReasoningMechanism
	// DefaultOn reports whether thinking runs when reasoning is unset; nil when unknown.
	DefaultOn *bool
	// Inherited names the documented model whose row answers for this one, set when
	// the tables do not list the model's own version. The other fields are that
	// row's, as strict as for the documented model.
	Inherited string
}

// ReasoningMechanism describes how a model takes its thinking instruction.
type ReasoningMechanism int

const (
	ReasoningMechanismUnknown ReasoningMechanism = iota
	ReasoningMechanismAdaptive
	ReasoningMechanismBudget
	ReasoningMechanismAdaptiveAndBudget
)

var (
	reasoningOverridesMu sync.RWMutex
	reasoningOverrides   = map[string]ReasoningSupport{}
)

// RegisterReasoningSupport registers a UI hint for models this build does not
// classify (a proxy alias, or a model newer than this build). A model whose
// string contains pattern reports info from ReasoningSupportFor; of two patterns the
// longer one answers, of two as long the first in the alphabet.
//
// Scope: this affects ONLY the ReasoningSupportFor hint, not the wire path. The
// enable/disable resolvers (reasoning.ResolveOff, reasoning.ResolveClaudeAdaptive,
// effort clamping) live in the lower-level reasoning package, which cannot read
// this registry, so the wire of a registered model still follows the tables.
func RegisterReasoningSupport(pattern string, info ReasoningSupport) {
	reasoningOverridesMu.Lock()
	defer reasoningOverridesMu.Unlock()
	reasoningOverrides[strings.ToLower(pattern)] = info
}

func lookupReasoningOverride(model string) (ReasoningSupport, bool) {
	reasoningOverridesMu.RLock()
	defer reasoningOverridesMu.RUnlock()
	m := strings.ToLower(model)
	closest, found := "", false
	for pattern := range reasoningOverrides {
		if strings.Contains(m, pattern) &&
			(!found || cmp.Or(cmp.Compare(len(closest), len(pattern)), cmp.Compare(pattern, closest)) < 0) {
			closest, found = pattern, true
		}
	}
	return reasoningOverrides[closest], found
}

func boolPtr(b bool) *bool { return &b }

// ReasoningSupportFor returns the reasoning-control hint for a model on a
// provider. Registered overrides win; then the models the shared tables classify
// for that provider; everything else returns Known=false
// (optimistic — the UI shows all controls and the API rejects what it cannot do).
func ReasoningSupportFor(model string, p reasoning.Provider) ReasoningSupport {
	if s, ok := lookupReasoningOverride(model); ok {
		return s
	}
	s := tableReasoningSupport(model, p)
	if documented, ok := reasoning.InheritedModel(model); ok {
		s.Inherited = documented
	}
	if p == reasoning.ProviderOpenAI && reasoning.OnOpenRouter(model) {
		s.CannotDisable = reasoning.ResolveOff(model, p) == reasoning.OffUnsupported
	}
	if p == reasoning.ProviderBedrock && reasoning.ResolveMechanism(model, false, false, true) == reasoning.MechanismNone {
		s.Efforts, s.Mechanism = nil, ReasoningMechanismUnknown
	}
	s.Efforts = slices.DeleteFunc(s.Efforts, func(level ReasoningEffort) bool { return !goesOutAsAsked(model, string(level), p) })
	return s
}

func goesOutAsAsked(route, level string, p reasoning.Provider) bool {
	switch p { //nolint:exhaustive // the other doors send every level the tables list
	case reasoning.ProviderOllama:
		return slices.Contains([]string{"low", "medium", "high", "max"}, level)
	case reasoning.ProviderOpenAI:
		return reasoning.DashScopeGuestEffort(route, level) == level
	}
	return true
}

func tableReasoningSupport(model string, p reasoning.Provider) ReasoningSupport {
	if reasoning.ClaudeSupportsThinking(model) {
		return ReasoningSupport{
			Supported:       true,
			Known:           true,
			CannotDisable:   reasoning.ResolveOff(model, p) == reasoning.OffUnsupported,
			RejectsSampling: reasoning.ClaudeRejectsSampling(model),
			Efforts:         toReasoningEfforts(reasoning.ClaudeEffortsFor(model, p)),
			Mechanism:       claudeMechanism(reasoning.ClaudeReasoningKindFor(model)),
			DefaultOn:       boolPtr(reasoning.ClaudeThinkingDefaultsOn(model)),
		}
	}

	if reasoning.IsGptOssModel(model) {
		return levelOnlySupport(model, p, reasoning.GptOssEfforts(), true)
	}

	if p == reasoning.ProviderBedrock && reasoning.IsNovaReasoningModel(model) {
		return levelOnlySupport(model, p, reasoning.NovaEfforts(), false)
	}

	if efforts := reasoning.BedrockGLMEfforts(model); p == reasoning.ProviderBedrock && len(efforts) > 0 {
		return levelOnlySupport(model, p, efforts, true)
	}

	if p == reasoning.ProviderBedrock && reasoning.IsBedrockNonReasoningModel(model) {
		return ReasoningSupport{Known: true, DefaultOn: boolPtr(false)}
	}

	if p == reasoning.ProviderBedrock && strings.Contains(model, "moonshotai.kimi-k3") {
		return ReasoningSupport{Supported: true, Known: true, CannotDisable: true, DefaultOn: boolPtr(true)}
	}

	if p == reasoning.ProviderBedrock && strings.Contains(model, "openai.") {
		return levelOnlySupport(model, p, nil, true)
	}

	if p == reasoning.ProviderOpenAI && reasoning.DashScopeQwen4(model) {
		return ReasoningSupport{
			Supported: true, Known: true, DefaultOn: boolPtr(true),
			Efforts:   []ReasoningEffort{ReasoningLow, ReasoningHigh, ReasoningXHigh},
			Mechanism: ReasoningMechanismAdaptiveAndBudget,
		}
	}

	if caps := reasoning.OpenAIReasoningCapsFor(model); caps.Known {
		return ReasoningSupport{
			Supported:       true,
			Known:           true,
			CannotDisable:   !caps.CanDisable && p != reasoning.ProviderOllama,
			RejectsSampling: reasoning.RejectsSamplingWhileThinking(model),
			Efforts:         toReasoningEfforts(caps.Efforts),
			Mechanism:       ReasoningMechanismAdaptive,
		}
	}

	if p == reasoning.ProviderOpenAI && reasoning.IsReasoningModel(model) {
		var defaultOn *bool
		if reasoning.QwenThinkingEnabledByFlag(model) {
			defaultOn = boolPtr(false)
		}
		return ReasoningSupport{
			Supported:       true,
			CannotDisable:   reasoning.NeverStopsThinking(model),
			RejectsSampling: reasoning.RejectsSamplingWhileThinking(model) || reasoning.GeminiIgnoresSampling(model),
			Efforts:         toReasoningEfforts(reasoning.DocumentedEfforts(model)),
			DefaultOn:       defaultOn,
		}
	}

	if p == reasoning.ProviderGoogleAI && reasoning.GeminiSupportsThinking(model) {
		mechanism, efforts := ReasoningMechanismBudget, []ReasoningEffort(nil)
		switch {
		case reasoning.GeminiUsesThinkingLevel(model), reasoning.GeminiTogglesThinkingByLevel(model):
			mechanism, efforts = ReasoningMechanismAdaptive, toReasoningEfforts(reasoning.DocumentedEfforts(model))
		}
		return ReasoningSupport{
			CannotDisable: reasoning.ResolveOff(model, p) == reasoning.OffUnsupported,
			Supported:     true,
			Known:         true,
			Efforts:       efforts,
			Mechanism:     mechanism,
			DefaultOn:     boolPtr(!reasoning.GeminiThinkingOffByDefault(model)),
		}
	}

	return ReasoningSupport{
		Supported:     reasoning.LikelyReasoningModel(model),
		Known:         false,
		CannotDisable: reasoning.ResolveOff(model, p) == reasoning.OffUnsupported,
	}
}

func levelOnlySupport(model string, p reasoning.Provider, efforts []string, defaultOn bool) ReasoningSupport {
	return ReasoningSupport{
		Supported:     true,
		Known:         true,
		CannotDisable: reasoning.ResolveOff(model, p) == reasoning.OffUnsupported,
		Efforts:       toReasoningEfforts(efforts),
		Mechanism:     ReasoningMechanismAdaptive,
		DefaultOn:     boolPtr(defaultOn),
	}
}

// toReasoningEfforts converts the resolver's raw effort strings to the public
// ReasoningEffort type for UI hints.
func toReasoningEfforts(efforts []string) []ReasoningEffort {
	if len(efforts) == 0 {
		return nil
	}
	out := make([]ReasoningEffort, len(efforts))
	for i, e := range efforts {
		out[i] = ReasoningEffort(e)
	}
	return out
}

func claudeMechanism(kind reasoning.ClaudeReasoningKind) ReasoningMechanism {
	switch kind {
	case reasoning.ClaudeReasoningAdaptiveOnly:
		return ReasoningMechanismAdaptive
	case reasoning.ClaudeReasoningBudgetOnly:
		return ReasoningMechanismBudget
	case reasoning.ClaudeReasoningAdaptiveAndBudget:
		return ReasoningMechanismAdaptiveAndBudget
	default:
		return ReasoningMechanismUnknown
	}
}
