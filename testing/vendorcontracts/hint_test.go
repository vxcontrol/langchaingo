package vendorcontracts

import (
	"errors"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

func TestTheSettingsHintSaysWhatTheDoorDoes(t *testing.T) {
	t.Parallel()

	providers := map[string]reasoning.Provider{
		"anthropic": reasoning.ProviderAnthropic, "openai": reasoning.ProviderOpenAI, "bedrock": reasoning.ProviderBedrock,
		"googleai": reasoning.ProviderGoogleAI, "vertex": reasoning.ProviderGoogleAI,
	}
	for _, s := range subjectsOf(loadContracts(t)) {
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
			if errors.As(o.err, &refused) != hint.CannotDisable {
				t.Errorf("the hint says CannotDisable=%t, the door answers %v", hint.CannotDisable, o.err)
			}
			for _, level := range hint.Efforts {
				o, err := s.call(ask{effort: level, tools: true}, true)
				require.NoError(t, err)
				if o.err != nil || o.warned("WithReasoning") {
					t.Errorf("the hint offers %s, the door answers %v, warnings %v", level, o.err, o.warnings)
				}
			}
		})
	}
}
