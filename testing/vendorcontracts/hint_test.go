package vendorcontracts

import (
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

func hintedWithoutARow() []*subject {
	subjects := []*subject{named("openai", hostAnthropic, "claude-sonnet-5-5"), named("openai", hostAnthropic, "claude-sonnet-5")}
	for _, host := range []string{"api.deepinfra.com/v1/openai", "ai-gateway.vercel.sh/v1", "api.together.ai/v1"} {
		for _, model := range []string{"claude-sonnet-5-5", "claude-haiku-5-5", "claude-opus-5", "claude-sonnet-5", "claude-opus-4-8"} {
			subjects = append(subjects, named("openai", host, "anthropic/"+model))
		}
	}
	for host, models := range map[string][]string{
		hostXAI: {"grok-code-fast-1", "grok-4.20-multi-agent"}, hostDashScope: {"qwq-plus", "qvq-max"},
		hostVLLM: {"Qwen/Qwen3-32B", "Qwen/QwQ-32B", "google/gemma-4-31b-it"},
	} {
		for _, model := range models {
			subjects = append(subjects, named("openai", host, model))
		}
	}
	return append(subjects, &subject{door: "ollama", host: "localhost:11434", model: "minimax-m4:cloud", apis: map[string]*contract{"": {}}})
}

func TestTheSettingsHintSaysWhatTheDoorDoes(t *testing.T) {
	t.Parallel()

	providers := map[string]reasoning.Provider{
		"anthropic": reasoning.ProviderAnthropic, "openai": reasoning.ProviderOpenAI, "bedrock": reasoning.ProviderBedrock,
		"googleai": reasoning.ProviderGoogleAI, "vertex": reasoning.ProviderGoogleAI, "ollama": reasoning.ProviderOllama,
	}
	for _, s := range append(subjectsOf(loadContracts(t)), hintedWithoutARow()...) {
		provider, hinted := providers[s.door]
		if readsTheVendorsCard := s.any().card != nil; !hinted || readsTheVendorsCard {
			continue
		}
		t.Run(s.name(), func(t *testing.T) {
			t.Parallel()

			route := s.model
			if s.door == "openai" {
				host, _, _ := strings.Cut(s.host, "/")
				host, _, _ = strings.Cut(host, ":")
				route = reasoning.RouteOn(s.model, host)
			}
			hint := llms.ReasoningSupportFor(route, provider)

			o, err := s.call(ask{off: true}, true)
			require.NoError(t, err)
			var refused *reasoning.ErrReasoningOffUnsupported
			inheritsTheRefusal := hint.CannotDisable && hint.Inherited != ""
			refuses := errors.As(o.err, &refused)
			staysOn := refuses || o.warned("WithReasoningDisabled")
			if (hint.CannotDisable && !staysOn || !hint.CannotDisable && refuses) && !inheritsTheRefusal {
				t.Errorf("the hint says CannotDisable=%t, the door answers %v, warnings %v", hint.CannotDisable, o.err, o.warnings)
			}
			onlyTheServerKnows := reasoning.OnOpenRouter(route) || s.door == "ollama" && len(hint.Efforts) == 0
			if want := distinctLevels(s); !onlyTheServerKnows && !containsAll(hint.Efforts, want) {
				t.Errorf("the hint offers %v, the vendor documents %v", hint.Efforts, want)
			}
			for _, level := range hint.Efforts {
				o, err := s.call(ask{effort: level, tools: true}, true)
				require.NoError(t, err)
				if o.err != nil || o.warned("WithReasoning") || !carriesADepth(o.sent[0].body) {
					t.Errorf("the hint offers %s, the door answers %v, warnings %v, sent %v", level, o.err, o.warnings, o.sent)
				} else if _, sent := effortOnWire(o.sent[0].body); sent != "" && !strings.EqualFold(sent, string(level)) {
					t.Errorf("the hint offers %s, the door sends %s and says nothing", level, sent)
				}
			}
			if s.door == "openai" && reasoning.IsReasoningModel(route) && !reasoning.TakesNoThinkingDepth(route) {
				o, err := s.call(ask{budget: 4096, maxTokens: 16000}, true)
				require.NoError(t, err)
				if len(o.sent) == 0 || !carriesADepth(o.sent[0].body) {
					t.Errorf("nothing says the model takes no thinking budget, the door answers %v, warnings %v", o.err, o.warnings)
				}
			}
		})
	}
}

func carriesADepth(body map[string]any) bool {
	effort, _ := effortOnWire(body)
	budget, _ := budgetOnWire(body)
	return effort != "" || budget != ""
}

func distinctLevels(s *subject) []string {
	var levels []string
	for _, c := range s.apis {
		for _, level := range c.effort.accepted {
			if c.effort.kind == "levels" && c.effort.same[level] == "" && !slices.Contains(levels, level) {
				levels = append(levels, level)
			}
		}
	}
	return levels
}

func containsAll(offered []llms.ReasoningEffort, levels []string) bool {
	return !slices.ContainsFunc(levels, func(level string) bool {
		return !slices.Contains(offered, llms.ReasoningEffort(level))
	})
}
