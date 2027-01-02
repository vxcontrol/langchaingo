package reasoning

import (
	"slices"
	"strings"
)

// LikelyReasoningModel reports whether a model probably reasons: everything
// IsReasoningModel knows, plus any name from a family whose current generations
// reason and which is not a known pre-reasoning generation.
//
// For UI hints only. Wire paths keep using IsReasoningModel.
func LikelyReasoningModel(model string) bool {
	if IsReasoningModel(model) {
		return true
	}

	for _, form := range modelSpellings(model) {
		if likelyReasoningFamily(form) {
			return true
		}
	}
	return false
}

// PredatesThinking reports a name of a generation, or a variant, its vendor lists as one
// that does not think.
func PredatesThinking(model string) bool {
	return slices.ContainsFunc(modelSpellings(model), func(form string) bool {
		return openAIPreReasoning(form) || openAIChatVariant(form) || qwenPreReasoning(form) || geminiKnownNonThinking(form) ||
			strings.HasPrefix(form, "claude-") && claudePreThinking(form) || mistralWithoutReasoning(form) ||
			strings.HasPrefix(form, "moonshot-v1") || strings.HasPrefix(form, "grok-") && strings.Contains(form, "-non-reasoning")
	})
}

// NamedForThinking reports weights that hold no switch: QwQ and every release its maker names
// after thinking.
func NamedForThinking(model string) bool {
	return ThinkingMarkedInName(model) || strings.Contains(strings.ToLower(model), "qwq")
}

func likelyReasoningFamily(m string) bool {
	if namesNonTextModality(m) {
		return false
	}

	switch {
	case strings.HasPrefix(m, "gpt-"):
		return !openAIPreReasoning(m) && !openAIChatVariant(m)
	case isOSeries(m):
		return true
	case strings.HasPrefix(m, "claude-"):
		return !claudePreThinking(m)
	case strings.HasPrefix(m, "gemini-"), strings.HasPrefix(m, "gemma-"):
		return !geminiKnownNonThinking(m)
	case strings.HasPrefix(m, "qwen"):
		return !qwenPreReasoning(m)
	case strings.HasPrefix(m, "qvq"):
		return true
	}
	return false
}

func namesNonTextModality(m string) bool {
	for _, modality := range []string{"embedding", "image", "audio", "realtime", "tts", "whisper", "transcribe"} {
		if strings.Contains(m, modality) {
			return true
		}
	}
	return false
}

func openAIPreReasoning(m string) bool {
	return strings.HasPrefix(m, "gpt-3") || strings.HasPrefix(m, "gpt-4")
}

func claudePreThinking(m string) bool {
	c := canonicalClaude(m)
	if strings.Contains(c, "claude-3-7") {
		return false
	}
	return strings.HasPrefix(c, "claude-2") ||
		strings.HasPrefix(c, "claude-v2") ||
		strings.HasPrefix(c, "claude-instant") ||
		strings.HasPrefix(c, "claude-3")
}

func qwenPreReasoning(m string) bool {
	return strings.HasPrefix(m, "qwen1") ||
		strings.HasPrefix(m, "qwen2") ||
		strings.HasPrefix(m, "qwen-1") ||
		strings.HasPrefix(m, "qwen-2")
}

func isOSeries(m string) bool {
	return len(m) > 1 && m[0] == 'o' && m[1] >= '1' && m[1] <= '9'
}
