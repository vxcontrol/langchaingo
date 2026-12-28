package reasoning

import (
	"encoding/json"
	"os"
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestOpenRoutersCatalogueDecidesWhatStaysOnAndWhatTakesADepth(t *testing.T) {
	t.Parallel()

	variantsReadAsTheirModel := []string{
		"openai/gpt-5.1-codex", "openai/gpt-5.1-codex-max", "openai/gpt-5.1-codex-mini", "openai/gpt-5.2-codex",
		"openai/gpt-5.6-luna-pro", "openai/gpt-5.6-sol-pro", "openai/gpt-5.6-terra-pro", "openai/gpt-6.1-terra-pro",
	}
	familiesNoTableCovers := []string{
		"google/gemini-omni-1.1-flash", "google/gemini-omni-1.2-flash", "liquid/lfm-3-1.7b", "meta/muse-ember",
		"meta/muse-ember-1.1", "meta/muse-glimmer-1.5", "meta/muse-glimmer-30b", "meta/muse-spark-1.1", "meta/muse-spark-1.2", "meta/muse-spark-1.3",
		"meta/muse-spark-open", "meta/muse-wonder", "perplexity/sonar-deep-research", "perplexity/sonar-pro-search",
		"perplexity/sonar-reasoning-pro", "prime-intellect/intellect-4", "reflection/beam-1.0-501b-a23b", "sakana/fugu-max", "stepfun/step-5", "subquadratic/subq-savant-1.5",
		"thinkingmachines/inkling-2-small",
	}
	noneAnswers400ThoughListed := []string{"mistralai/mistral-large-4-0"}
	differs := slices.Concat(variantsReadAsTheirModel, familiesNoTableCovers, noneAnswers400ThoughListed)

	raw, err := os.ReadFile("testdata/openrouter_models.json")
	require.NoError(t, err)
	var catalogue []struct {
		ID        string `json:"id"`
		Mandatory bool   `json:"mandatory"`
		Depth     bool   `json:"depth"`
	}
	require.NoError(t, json.Unmarshal(raw, &catalogue))
	require.NotEmpty(t, catalogue)

	for _, model := range catalogue {
		staysOn := ResolveOff("openrouter/"+model.ID, ProviderOpenAI) == OffUnsupported
		assert.Equal(t, slices.Contains(differs, model.ID), staysOn != model.Mandatory, "%s: mandatory %v", model.ID, model.Mandatory)
		if model.Depth {
			assert.True(t, AcceptsEffortWire("openrouter/"+model.ID), "%s lists a level or a budget", model.ID)
		}
	}
}
