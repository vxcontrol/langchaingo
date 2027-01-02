package reasoning

import (
	"fmt"
	"strings"
)

// Provider identifies the calling provider so ResolveOff can pick the right
// disable wire for a model. It is passed by the adapter, which always knows it.
type Provider int

const (
	ProviderUnknown Provider = iota
	ProviderAnthropic
	ProviderBedrock
	ProviderOpenAI
	ProviderGoogleAI
	ProviderOllama

	// providerCount must stay last: a new provider goes above it.
	providerCount
)

// OffWire is how a provider expresses "thinking off" for a given model. It is the
// single decision point shared by every adapter, keyed off the same model tables
// the enable path uses, so Off and On can never classify a model differently.
type OffWire int

const (
	// OffOmit sends no reasoning field: the model does not think by default (or the
	// provider needs no explicit signal), so omitting already yields "off".
	OffOmit OffWire = iota
	// OffDisableClaude → Anthropic thinking:{type:"disabled"}.
	OffDisableClaude
	// OffZeroBudget → Google thinkingBudget:0.
	OffZeroBudget
	// OffMinimalLevel → the lowest level: Google thinking_level:"minimal", Ollama think:false.
	OffMinimalLevel
	// OffEffortNone → the effort "none": OpenAI reasoning_effort, Bedrock Converse reasoning.effort.
	OffEffortNone
	// OffDisableDashScope → DashScope enable_thinking:false.
	OffDisableDashScope
	// OffDisableThinkingObject → thinking:{type:"disabled"} on an OpenAI-shaped door.
	OffDisableThinkingObject
	// OffDisableThinkBool → Ollama think:false.
	OffDisableThinkBool
	OffBetweenToolsClaude
	// OffUnsupported: a known mandatory-thinking model that cannot be disabled
	// (adaptive-only Claude, OpenAI o-series). The adapter returns a typed error.
	OffUnsupported
	// OffChatTemplate → chat_template_kwargs:{<ChatTemplateOffSwitch>:<ChatTemplateSwitchValue>}.
	OffChatTemplate
)

// ErrReasoningOffUnsupported is returned when reasoning is explicitly disabled
// (WithReasoningDisabled) on a model whose thinking the serving host can neither
// turn off nor lower to the model's lowest level.
type ErrReasoningOffUnsupported struct{ Model string }

func (e *ErrReasoningOffUnsupported) Error() string {
	return fmt.Sprintf("reasoning cannot be disabled for model %q", e.Model)
}

// ResolveOff decides how to disable thinking for a model on a provider, from the
// same capability tables the enable path reads. Unknown models get the provider's
// best-effort disable wire rather than a silent omit, so a caller's explicit
// "off" is honored wherever the provider can honor it.
func ResolveOff(model string, p Provider) OffWire {
	if p == ProviderOpenAI && OnOpenRouter(model) {
		if openRouterKeepsThinkingOn(model) {
			return OffUnsupported
		}
		return OffEffortNone
	}
	if isClaudeModel(model) {
		switch {
		case ClaudeThinkingAlwaysOn(model):
			return OffUnsupported // Fable 5 / Mythos 5: thinking cannot be disabled
		case ClaudeTurnsOffBetweenTools(model):
			if p == ProviderOpenAI && !ClaudeThinkingObjectRoute(model) {
				return OffUnsupported
			}
			return OffBetweenToolsClaude
		case ClaudeThinkingDefaultsOn(model):
			if p == ProviderOpenAI {
				if !ClaudeThinkingObjectRoute(model) {
					return OffUnsupported
				}
				return OffDisableThinkingObject
			}
			return OffDisableClaude
		default:
			return OffOmit // off by default (Opus 4.7/4.8, 4.6, budget-only): omit == off
		}
	}

	switch p {
	case ProviderOllama:
		if IsGptOssModel(model) || ollamaThinksAlways(model) {
			return OffMinimalLevel
		}
		return OffDisableThinkBool
	case ProviderGoogleAI:
		if !GeminiCanDisable(model) {
			return OffUnsupported
		}
		// Known non-thinking families reject thinkingBudget:0, so omit rather than
		// send it; unknown Gemini/Gemma names stay optimistic (attempt budget:0).
		if geminiKnownNonThinking(model) {
			return OffOmit
		}
		if GeminiTogglesThinkingByLevel(model) || GeminiUsesThinkingLevel(model) {
			return OffMinimalLevel
		}
		return OffZeroBudget
	case ProviderOpenAI:
		return openAIOffWire(model)
	case ProviderBedrock:
		return bedrockOffWire(model)
	default:
		return omitUnlessMandatory(model)
	}
}

func omitUnlessMandatory(model string) OffWire {
	if mandatoryThinking(model) {
		return OffUnsupported
	}
	return OffOmit
}

func isClaudeModel(model string) bool {
	return strings.Contains(claudeName(baseModelName(model)), "claude")
}

// openAIMandatoryReasoning reports the OpenAI reasoning families that cannot be
// hard-disabled (their effort floor is minimal/low). GPT-5.x and unknowns are
// treated as disablable and left to the API to reject if wrong.
func openAIMandatoryReasoning(model string) bool {
	for _, form := range modelSpellings(model) {
		if hasGeneration(form, "o1") ||
			hasGeneration(form, "o3") ||
			hasGeneration(form, "o4-mini") {
			return true
		}
	}
	return false
}

// OffByOmission reports whether leaving the reasoning fields off the request is
// how the model's own API turns its thinking off.
func OffByOmission(model string) bool {
	if QwenThinkingEnabledByFlag(model) {
		return true
	}
	for _, form := range modelSpellings(model) {
		for _, family := range magistralSpellings {
			if strings.HasPrefix(form, family) {
				return true
			}
		}
	}
	return false
}

// magistralSpellings mirrors the alias group of magistral in testdata/mistral_models.json.
var magistralSpellings = []string{"magistral", "mistral-medium", "mistral-small", "mistral-vibe-cli"}

func disablesByThinkingObject(model string) bool {
	for _, form := range modelSpellings(model) {
		if hasGeneration(form, "minimax-m3") && !hasGeneration(form, "minimax-m3.1-flash") {
			return true
		}
		for _, generation := range []string{
			"glm-4.5", "glm-4.6", "glm-4.7", "glm-5", "glm-5.1",
			"kimi-k2.5", "kimi-k2.6", "deepseek-v4", "deepseek-flash",
		} {
			if hasGeneration(form, generation) {
				return true
			}
		}
	}
	return false
}

func thinkingObjectOffOnHost(model string) OffWire {
	if dashScopeGuestSpelling(model) != "" {
		return OffDisableDashScope
	}
	if ServedByMistral(model) {
		return OffOmit
	}
	return OffDisableThinkingObject
}

func openAIOffWire(model string) OffWire {
	if template, ok := chatTemplateOf(model); ok {
		if template.argument == "" {
			return OffUnsupported
		}
		return OffChatTemplate
	}
	if !IsReasoningModel(model) {
		return OffOmit // non-reasoning model does not think
	}
	if dashScopeKimiDisablesThinking(model) {
		return OffDisableDashScope
	}
	if mandatoryThinking(model) || GeminiThinksAlways(model) {
		return OffUnsupported
	}
	if OffByOmission(model) {
		return OffOmit
	}
	if QwenThinkingRequiresStream(model) || QwenThinkingOffByFlag(model) || dashScopeDeepSeekV3(model) {
		return OffDisableDashScope
	}
	if disablesByThinkingObject(model) {
		return thinkingObjectOffOnHost(model)
	}
	// The disable token rides on the effort field, so a door that refuses that
	// field cannot express "off" at all.
	if caps := OpenAIReasoningCapsFor(model); caps.Known && !caps.CanDisable {
		return OffUnsupported
	}
	if !AcceptsEffortWire(model) {
		return OffUnsupported
	}
	return OffEffortNone
}

func dashScopeKimiDisablesThinking(model string) bool {
	route := dashScopeGuestRoute(model)
	if route == "" || strings.HasPrefix(route, "kimi/") {
		return false
	}
	return hasGeneration(route, "kimi-k3")
}

// openRouterKeepsThinkingOn mirrors "mandatory" of OpenRouter's model records (testdata/openrouter_models.json).
func openRouterKeepsThinkingOn(model string) bool {
	for _, form := range modelSpellings(model) {
		switch {
		case strings.HasPrefix(form, "qwen3.8-max"), hasGeneration(form, "qwen3.8-2.4t-a95b"),
			strings.HasPrefix(form, "grok-4.20-multi-agent"), strings.HasPrefix(form, "ergo-"),
			hasFamily(form, "gemini-3.5"), hasFamily(form, "gemini-3.6"), gemini4Product(form) == "helium",
			hasGeneration(form, "kimi-k3.2-flash"):
			return true
		case strings.HasPrefix(form, "qwen"), strings.HasPrefix(form, "qwq"), strings.HasPrefix(form, "qvq"),
			hasGeneration(form, "kimi-k3"), hasGeneration(form, "grok-4.20"), hasGeneration(form, "gpt-6.2-cyber"):
			return false
		}
	}
	if isClaudeModel(model) {
		return ClaudeThinkingAlwaysOn(model) || ClaudeTurnsOffBetweenTools(model)
	}
	return AlwaysThinks(model)
}

func AlwaysThinks(model string) bool {
	caps := OpenAIReasoningCapsFor(model)
	return mandatoryThinking(model) || caps.Known && !caps.CanDisable || GeminiThinksAlways(model)
}

func GeminiThinksAlways(model string) bool {
	return GeminiSupportsThinking(model) && !GeminiCanDisable(model)
}

func ollamaThinksAlways(model string) bool {
	for _, form := range modelSpellings(model) {
		if strings.HasPrefix(form, "glm-5.3") || strings.HasPrefix(form, "glm-5.4") || strings.HasPrefix(form, "minimax-m2.7") {
			return true
		}
	}
	return false
}

func mandatoryThinking(model string) bool {
	for _, form := range modelSpellings(model) {
		if strings.HasPrefix(form, "glm-5.3") ||
			strings.HasPrefix(form, "qvq") ||
			hasGeneration(form, "glm-5-3") ||
			hasGeneration(form, "glm-5.4") ||
			hasGeneration(form, "glm-5-4") ||
			hasGeneration(form, "minimax-m3.1-flash") ||
			hasGeneration(form, "minimax-m4") ||
			form == "grok-build-latest" ||
			strings.HasPrefix(form, "grok-4.5") ||
			strings.HasPrefix(form, "grok-4.6") ||
			strings.HasPrefix(form, "grok-4.7") ||
			strings.HasPrefix(form, "minimax-m2") ||
			form == "glm-latest" ||
			form == "glm-flash-latest" ||
			strings.HasPrefix(form, "kimi-k2-thinking") ||
			strings.HasPrefix(form, "kimi-k2.7-code") ||
			hasGeneration(form, "kimi-k3") ||
			hasGeneration(form, "qwen3.8-2.4t-a95b") ||
			form == "qwen3.7-max-2026-05-17" ||
			strings.HasPrefix(form, "gpt-oss") ||
			hasGeneration(form, "amazon-ergo-1.0") ||
			strings.HasPrefix(form, "aion-") ||
			strings.HasPrefix(form, "step-3") ||
			strings.HasPrefix(form, "reka-flash-3") ||
			strings.HasPrefix(form, "fugu-ultra") ||
			strings.HasPrefix(form, "nex-n2") ||
			strings.HasPrefix(form, "lfm-2.5") ||
			strings.HasPrefix(form, "deepseek-r1") ||
			strings.HasPrefix(form, "deepseek-reasoner") ||
			strings.HasPrefix(form, "mistral-large-4") ||
			strings.HasPrefix(form, "mistral-5-") ||
			strings.Contains(form, "trinity-large-thinking") {
			return true
		}
	}
	return false
}
