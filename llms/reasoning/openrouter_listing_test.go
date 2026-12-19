package reasoning

import (
	"encoding/json"
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestThinkingStaysOnWhereOpenRoutersCatalogueSaysMandatory(t *testing.T) {
	t.Parallel()

	const (
		variant = "the GPT table reads the variant as its model"
		unruled = "no table covers the family, so none goes out and OpenRouter answers 400"
	)
	differs := map[string]string{
		"mistralai/mistral-large-4-0":      "Mistral answers none with 400 although the catalogue lists it",
		"openai/gpt-5.1-codex":             variant,
		"openai/gpt-5.1-codex-max":         variant,
		"openai/gpt-5.1-codex-mini":        variant,
		"openai/gpt-5.2-codex":             variant,
		"openai/gpt-5.6-luna-pro":          variant,
		"openai/gpt-5.6-sol-pro":           variant,
		"openai/gpt-5.6-terra-pro":         variant,
		"openai/gpt-6.1-terra-pro":         variant,
		"meta/muse-spark-1.1":              unruled,
		"meta/muse-spark-1.2":              unruled,
		"meta/muse-spark-1.3":              unruled,
		"meta/muse-spark-open":             unruled,
		"perplexity/sonar-deep-research":   unruled,
		"perplexity/sonar-pro-search":      unruled,
		"perplexity/sonar-reasoning-pro":   unruled,
		"thinkingmachines/inkling-2-small": unruled,
	}

	raw, err := os.ReadFile("testdata/openrouter_models.json")
	require.NoError(t, err)
	var catalogue []struct {
		ID        string `json:"id"`
		Mandatory bool   `json:"mandatory"`
	}
	require.NoError(t, json.Unmarshal(raw, &catalogue))
	require.NotEmpty(t, catalogue)

	for _, model := range catalogue {
		name := "openrouter/" + model.ID
		if !IsReasoningModel(name) {
			continue
		}
		agrees := (ResolveOff(name, ProviderOpenAI) == OffUnsupported) == model.Mandatory
		reason, listed := differs[model.ID]
		assert.Equal(t, listed, !agrees, "%s: mandatory %v, %s", model.ID, model.Mandatory, reason)
	}
}
