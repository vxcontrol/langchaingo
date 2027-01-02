package bedrock

import (
	"slices"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/bedrock/internal/bedrockclient"
)

func legacyCarriesPenalties(model string) bool {
	return bedrockclient.GetProvider(model) == "ai21" && !bedrockclient.IsAi21Jamba(model)
}

func legacyCarriesCandidateCount(model string) bool {
	switch bedrockclient.GetProvider(model) {
	case "ai21":
		return true
	case "cohere":
		return !bedrockclient.IsCohereCommandR(model)
	}
	return false
}

func unreadBedrockOptions(model string, converse bool, opts llms.CallOptions) []llms.Warning {
	const unread = "the bedrock request for this model has no field for it"

	carried := []string{"WithTopK"}
	if !converse {
		if legacyCarriesPenalties(model) {
			carried = append(carried,
				"WithRepetitionPenalty", "WithFrequencyPenalty", "WithPresencePenalty")
		}
		if legacyCarriesCandidateCount(model) {
			carried = append(carried, "WithCandidateCount")
		}
	}

	var warn llms.Warnings
	warn.AddUnreadExtraBody(model, opts, extraBodyUnread)
	warn.AddUnreadOptions(model, opts, unread, carried...)
	return warn.List()
}

const extraBodyUnread = "this door does not merge WithExtraBody into the request"

func explain(err error, changed []llms.Warning) error {
	refused := &llms.Warnings{}
	for _, warning := range slices.Concat(llms.WarningsOf(err), changed) {
		refused.Add(warning)
	}
	return refused.Explain(err)
}
