package reasoning

import "strings"

// IsClaude reports whether model names a Claude model, under any route, region
// or platform prefix.
func IsClaude(model string) bool {
	for _, form := range modelSpellings(model) {
		if _, _, ok := claudeID(claudeName(form)); ok {
			return true
		}
	}
	return false
}

func IsGemini(model string) bool {
	return strings.HasPrefix(baseModelName(model), "gemini-")
}

func servedByGoogle(model string) bool {
	return IsGemini(model) || strings.HasPrefix(baseModelName(model), "gemma-")
}

// ForClaude returns the part of r that may go back to the Claude model target:
// nothing that another model wrote, and no block without a signature. Reasoning
// whose writer is unknown keeps its signed blocks.
func ForClaude(r *ContentReasoning, target string) *ContentReasoning {
	if r.IsEmpty() || writtenByAnother(r, target, IsClaude) {
		return nil
	}
	blocks := r.Sequence()
	signed := make([]Block, 0, len(blocks))
	for _, block := range blocks {
		if block.Redacted != nil || len(block.Signature) > 0 {
			signed = append(signed, block)
		}
	}
	if len(signed) == len(blocks) {
		return r
	}
	return FromBlocks(signed).WrittenBy(r.Model)
}

// ForGemini returns r when a Gemini or Gemma model wrote it, whichever target is:
// Google asks for its signatures unchanged when the model of a conversation changes.
func ForGemini(r *ContentReasoning, target string) *ContentReasoning {
	if writtenByAnother(r, target, servedByGoogle) {
		return nil
	}
	return r
}

// ForConverse returns r to the Bedrock model that wrote it, and only its readable
// text to any other: a signature and an encrypted block belong to their writer.
func ForConverse(r *ContentReasoning, target string) *ContentReasoning {
	if r == nil || r.Model == "" || bedrockModelWithoutRegion(r.Model) == bedrockModelWithoutRegion(target) {
		return r
	}
	blocks := r.Sequence()
	readable := make([]Block, 0, len(blocks))
	for _, block := range blocks {
		if block.Text == "" {
			continue
		}
		block.Signature, block.Redacted = nil, nil
		readable = append(readable, block)
	}
	return FromBlocks(readable).WrittenBy(r.Model)
}

func writtenByAnother(r *ContentReasoning, target string, sameFamily func(string) bool) bool {
	return r != nil && r.Model != "" && r.Model != target && !sameFamily(r.Model)
}
