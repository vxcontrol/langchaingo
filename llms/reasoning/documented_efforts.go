package reasoning

import "slices"

// DocumentedEfforts returns the distinct levels a vendor documents for a model the
// doors pass any level to: levels it runs alike appear once, nil means none recorded.
func DocumentedEfforts(model string) []string {
	if OnOpenRouter(model) {
		return nil
	}
	if template, ok := chatTemplateOf(model); ok {
		return slices.Clone(template.efforts)
	}
	if GeminiSupportsThinking(model) {
		return geminiEfforts(model)
	}
	_, onDashScope := dashScopeRouteName(model)
	for _, form := range modelSpellings(model) {
		switch {
		case hasGeneration(form, "qwen3.8"), withoutTag(form) == "qwen3.6-flash":
			return []string{"low", "medium", "xhigh"}
		case onDashScope && hasGeneration(form, "glm-5.1"):
			return []string{"high", "xhigh"}
		case hasGeneration(form, "glm-5.2"), onDashScope && form == "deepseek-v4-pro":
			return []string{"high", "max"}
		case hasGeneration(form, "deepseek-v4"), hasGeneration(form, "deepseek-v4.1"), withoutTag(form) == "deepseek-flash":
			return []string{"low", "high", "max"}
		case hasGeneration(form, "gpt-5.3-codex"):
			return []string{"low", "medium", "high", "xhigh"}
		}
	}
	return nil
}

func geminiEfforts(model string) []string {
	if levels := GeminiThinkingLevels(model); levels != nil {
		return levels
	}
	switch {
	case GeminiTogglesThinkingByLevel(model):
		return []string{"high"}
	case GeminiAcceptsMinimalLevel(model):
		return []string{"minimal", "low", "medium", "high"}
	}
	return []string{"low", "medium", "high"}
}
