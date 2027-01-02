package llms

import (
	"encoding/json"
	"slices"
)

// CachedContent asks a vendor that takes cache markers, Anthropic and Amazon Bedrock, to
// cache the request up to the part it wraps. The other doors send the part alone.
type CachedContent struct {
	ContentPart
	CacheControl *CacheControl
}

func (c CachedContent) MarshalJSON() ([]byte, error) {
	part, err := json.Marshal(c.ContentPart)
	if err != nil || c.CacheControl == nil {
		return part, err
	}
	fields := map[string]any{}
	if err := json.Unmarshal(part, &fields); err != nil {
		return nil, err
	}
	fields["cache_control"] = c.CacheControl
	return json.Marshal(fields)
}

// WithoutCacheMarkers returns the messages with the wrapped part in place of each CachedContent.
func WithoutCacheMarkers(messages []MessageContent) []MessageContent {
	return mapParts(messages, func(part ContentPart) ContentPart {
		if cached, ok := part.(CachedContent); ok {
			return cached.ContentPart
		}
		return part
	})
}

func mapParts(messages []MessageContent, change func(ContentPart) ContentPart) []MessageContent {
	changed := slices.Clone(messages)
	for i := range changed {
		changed[i].Parts = slices.Clone(changed[i].Parts)
		for j, part := range changed[i].Parts {
			changed[i].Parts[j] = change(part)
		}
	}
	return changed
}
