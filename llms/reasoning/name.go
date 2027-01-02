package reasoning

import (
	"cmp"
	"regexp"
	"strings"
)

// modelSpellings returns the forms a capability rule may match against. Every form
// added here widens the rules that read it, so a new one must never let a rule match
// a model the bare name would not. A version missing from lines.go arrives as the
// release it follows, so a table row keyed on that version never fires until it is listed there.
func modelSpellings(model string) []string {
	vendor, bare := splitModelName(model)
	if bare == "" {
		return nil
	}
	if earlier, ok := earlierNames[bare]; ok && vendor == "" {
		return []string{earlier, bare}
	}
	bare = inheritedOrSelf(bare)
	if vendor == "" {
		return []string{bare}
	}
	return []string{bare, vendor + "-" + bare}
}

func splitModelName(model string) (vendor, bare string) {
	m := routedName(model)
	m = stripFineTuneWrapper(m)
	m = stripBedrockRegion(m)

	vendor, bare = splitPlatformPrefix(m)
	bare = documentedAlias(ollamaLibrarySpelling(bare))
	if vendor == "" {
		if dashVendor, stripped, ok := stripDashWrittenVendor(bare); ok {
			return dashVendor, stripped
		}
	}
	return vendor, bare
}

func routedName(model string) string {
	m := strings.ToLower(model)
	idx := strings.LastIndex(m, "/")
	if idx == -1 {
		return m
	}
	route, name := m[:idx], m[idx+1:]
	if strings.HasPrefix(route[strings.LastIndex(route, "/")+1:], "~") {
		return newestAlias(name)
	}
	return name
}

// vendorAliases entries must be backed by a vendor page that serves both names with one model.
var vendorAliases = map[string]string{
	"gemini-4-argon": "gemini-4-carbon",
	"gemini-helium":  "gemini-4-helium",
	"zai-glm-5":      "zai-glm-5-3", "zai-glm-latest": "zai-glm-5-3",
	"qwen-plus-latest": "qwen-plus", "qwen-turbo-latest": "qwen-turbo",
	"qwen3-max-2026-01-23": "qwen3-max", "qwen3-max-preview": "qwen3-max",
	"qwen3-vl-plus-2025-12-19": "qwen3-vl-plus",
	"mistral-large-latest":     "mistral-large-4", "mistral-large-4-0": "mistral-large-4",
	"mistral-5-0-flash": "mistral-5-flash", "mistral-5-0-nano": "mistral-5-nano",
}

// qwenSnapshotsFrom entries come from Model Studio's pages: the first dated
// snapshot they list with the stable id's thinking.
var qwenSnapshotsFrom = map[string]string{
	"qwen-plus": "2025-04-28", "qwen-flash": "2025-07-28", "qwen3-vl-flash": "2025-10-15",
}

func ollamaLibrarySpelling(name string) string {
	rest, ok := strings.CutPrefix(name, "gemma")
	if !ok || rest == "" || rest[0] < '0' || rest[0] > '9' {
		return name
	}
	version, _, _ := strings.Cut(rest, ":")
	return "gemma-" + version + "-it"
}

// undottedVersion matches what a deployment or a gateway alias writes for gpt-5.6 and
// kimi-k2.5 (gpt-5-6, kimi-k25), and Fireworks for kimi-k2.6 (kimi-k2p6).
var undottedVersion = regexp.MustCompile(`^(\d)(p|-?)(0|[1-9]\d?)($|[-:].*)`)

func dotVersion(bare string) string {
	for i := range lineFamilies {
		family := &lineFamilies[i]
		rest, _ := strings.CutPrefix(bare, family.prefix)
		written := undottedVersion.FindStringSubmatch(rest)
		if written == nil || rest == bare {
			continue
		}
		major, sign, minor := written[1], written[2], written[3]
		if sign == "p" || sign == "-" && family.prefix == "gpt-" ||
			sign == "" && minor != "0" && family.lists(major+"."+minor) {
			return family.prefix + major + "." + minor + written[4]
		}
	}
	return bare
}

func documentedAlias(bare string) string {
	bare = dotVersion(bare)
	if strings.HasPrefix(bare, "qwen") {
		bare = strings.TrimSuffix(bare, "-us")
	}
	if alias, ok := vendorAliases[bare]; ok {
		return alias
	}
	for _, pair := range [][2]string{
		{"gemini-4-argon", "gemini-4-carbon"},
		{"gemini-helium", "gemini-4-helium"},
	} {
		if rest, ok := strings.CutPrefix(bare, pair[0]); ok && len(rest) > 0 && (rest[0] == '-' || rest[0] == ':') {
			return pair[1] + rest
		}
	}
	if strings.HasPrefix(bare, "gemini-") {
		bare = newestAlias(bare)
	}
	for stable, first := range qwenSnapshotsFrom {
		date, ok := strings.CutPrefix(bare, stable+"-")
		if ok && len(date) == len(first) && date[4] == '-' && date >= first {
			return stable
		}
	}
	return bare
}

func inheritedOrSelf(bare string) string {
	documented, _ := inheritLine(bare)
	return cmp.Or(documented, bare)
}

// dashWrittenVendors are platform prefixes a vendor also publishes with a dash
// where splitPlatformPrefix only reads a dot. Adding one here must be backed by
// a vendor listing that names both spellings as one model.
var dashWrittenVendors = []string{"zai"}

// earlierNames entries must be backed by a vendor page that serves both names with one model.
var earlierNames = map[string]string{"deepseek-flash": "deepseek-v4-flash"}

func stripDashWrittenVendor(model string) (vendor, rest string, ok bool) {
	for _, vendor := range dashWrittenVendors {
		if rest, ok := strings.CutPrefix(model, vendor+"-"); ok && rest != "" {
			return vendor, rest, true
		}
	}
	return "", "", false
}

func stripBedrockRegion(model string) string {
	for _, prefix := range bedrockRegionPrefixes {
		if rest, ok := strings.CutPrefix(model, prefix); ok && rest != "" {
			return rest
		}
	}
	return model
}

func splitPlatformPrefix(model string) (vendor, rest string) {
	rest = model
	for {
		idx := strings.Index(rest, ".")
		if idx <= 0 || !isAlpha(rest[:idx]) {
			return vendor, rest
		}
		vendor, rest = rest[:idx], rest[idx+1:]
	}
}

// withoutTag drops the variant a router writes behind a name: qwen3.6-flash:nitro.
func withoutTag(name string) string {
	name, _, _ = strings.Cut(name, ":")
	return name
}

// hasGeneration rejects a trailing digit, so it must not be used where the digits
// that follow are a date rather than a later generation.
func hasGeneration(model, generation string) bool {
	rest, ok := strings.CutPrefix(model, generation)
	if !ok || strings.HasPrefix(rest, "bit") { // GLM-5-4bit is GLM-5 in 4-bit weights
		return false
	}
	return rest == "" || rest[0] < '0' || rest[0] > '9'
}

func stripFineTuneWrapper(model string) string {
	rest, ok := strings.CutPrefix(model, "ft:")
	if !ok {
		return model
	}
	base, _, _ := strings.Cut(rest, ":")
	if base == "" {
		return model
	}

	return base
}
