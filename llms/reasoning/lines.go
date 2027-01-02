package reasoning

import (
	"cmp"
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// InheritedModel returns the documented model whose rules a name follows when the
// tables do not list the name's own version: claude-opus-6 follows claude-opus-5-6.
func InheritedModel(model string) (string, bool) {
	if _, id, ok := claudeID(claudeName(model)); ok {
		return inheritClaude(id)
	}
	if bedrockLists(model) {
		return "", false
	}
	_, bare := splitModelName(model)
	documented, inherited := inheritLine(bare)
	if !inherited {
		return "", false
	}
	return documented, true
}

var claudeReleases = map[string][]generation{
	"opus": {
		only(4, 0, "claude-opus-4-0"), only(4, 1, "claude-opus-4-1"), only(4, 5, "claude-opus-4-5"),
		only(4, 6, "claude-opus-4-6"), only(4, 7, "claude-opus-4-7"), only(4, 8, "claude-opus-4-8"),
		only(5, 0, "claude-opus-5"), only(5, 5, "claude-opus-5-5"), only(5, 6, "claude-opus-5-6"),
	},
	"sonnet": {
		only(4, 0, "claude-sonnet-4-0"), only(4, 5, "claude-sonnet-4-5"), only(4, 6, "claude-sonnet-4-6"),
		only(5, 0, "claude-sonnet-5"), only(5, 5, "claude-sonnet-5-5"), only(5, 6, "claude-sonnet-5-6"),
	},
	"haiku":  {only(4, 5, "claude-haiku-4-5"), only(5, 5, "claude-haiku-5-5")},
	"fable":  {only(5, 0, "claude-fable-5"), only(5, 1, "claude-fable-5-1"), only(5, 2, "claude-fable-5-2")},
	"mythos": {only(5, 0, "claude-mythos-5"), only(5, 1, "claude-mythos-5-1"), only(5, 2, "claude-mythos-5-2")},
}

func claudeVersion(canonical string) (tier string, major, minor int, ok bool) {
	canonical, _, _ = strings.Cut(canonical, ":")
	rest, ok := strings.CutPrefix(canonical, "claude-")
	if !ok {
		return "", 0, 0, false
	}
	parts := strings.Split(rest, "-")
	if len(parts) < 2 {
		return "", 0, 0, false
	}
	if isDigits(parts[0]) {
		return claudeVersionBeforeTier(parts)
	}
	if line := claudeReleases[parts[0]]; parts[1] == "latest" && len(line) > 0 {
		newest := slices.MaxFunc(line, compareVersions)
		return parts[0], newest.major, newest.minor, true
	}
	if major, ok = claudeVersionNumber(parts[1]); !ok {
		return "", 0, 0, false
	}
	if major > 9 {
		_, listed, _ := nearest(claudeReleases[parts[0]], major/10, major%10)
		return parts[0], major / 10, major % 10, listed
	}
	if len(parts) > 2 {
		minor, _ = claudeVersionNumber(parts[2])
	}
	return parts[0], major, minor, true
}

func claudeVersionNumber(token string) (int, bool) {
	digits := len(token) - len(strings.TrimLeft(token, "0123456789"))
	if digits == 0 || digits > 2 || digits < len(token) && 'a' <= token[digits] && token[digits] <= 'z' {
		return 0, false
	}
	n, _ := strconv.Atoi(token[:digits])
	return n, true
}

func claudeVersionBeforeTier(parts []string) (tier string, major, minor int, ok bool) {
	major, _ = strconv.Atoi(parts[0])
	rest := parts[1:]
	if len(rest) > 1 && len(rest[0]) <= 2 && isDigits(rest[0]) {
		minor, _ = strconv.Atoi(rest[0])
		rest = rest[1:]
	}
	if !isClaudeTier(rest[0]) {
		return "", 0, 0, false
	}
	return rest[0], major, minor, true
}

func inheritClaude(canonical string) (string, bool) {
	tier, major, minor, ok := claudeVersion(canonical)
	if !ok {
		return "", false
	}
	g, listed, found := nearest(claudeReleases[tier], major, minor)
	if listed || !found {
		return "", false
	}
	return g.members[""], true
}

func documentedClaude(canonical string) (string, bool) {
	tier, major, minor, ok := claudeVersion(canonical)
	if !ok {
		return "", false
	}
	g, _, found := nearest(claudeReleases[tier], major, minor)
	return g.members[""], found
}

type generation struct {
	major, minor int
	members      map[string]string
}

func only(major, minor int, id string) generation {
	return generation{major, minor, map[string]string{"": id}}
}

func (g generation) before(major, minor int) bool {
	return g.major < major || g.major == major && g.minor < minor
}

func compareVersions(a, b generation) int {
	return cmp.Or(cmp.Compare(a.major, b.major), cmp.Compare(a.minor, b.minor))
}

func nearest(line []generation, major, minor int) (g generation, listed, found bool) {
	for _, candidate := range line {
		if candidate.major == major && candidate.minor == minor {
			return candidate, true, true
		}
		if candidate.before(major, minor) && (!found || g.before(candidate.major, candidate.minor)) {
			g, found = candidate, true
		}
	}
	return g, false, found
}

func atOrBelow(line []generation, top generation) []generation {
	var below []generation
	for _, g := range line {
		if !top.before(g.major, g.minor) {
			below = append(below, g)
		}
	}
	slices.SortFunc(below, func(a, b generation) int { return compareVersions(b, a) })
	return below
}

type lineFamily struct {
	prefix     string
	lines      map[string][]generation
	products   []string
	qualifiers []string
	stages     []string
	// compounds maps a token to the product it extends: lite after flash is flash-lite.
	compounds map[string]string
	// sizes lets parameter counts (26b, a4b) stand without changing the line.
	sizes bool
	// openWeights lets a quantization (fp8, awq) stand without changing the line.
	openWeights bool
	// dashMinor reads glm-5-3 as 5.3; decimalMinor reads grok-4.20 as 4.2.
	dashMinor, decimalMinor bool
}

var lineFamilies = []lineFamily{
	{
		prefix: "gemini-",
		lines: map[string][]generation{
			"flash": {
				{2, 0, map[string]string{"": "gemini-2.0-flash"}}, {2, 5, map[string]string{"": "gemini-2.5-flash"}},
				{3, 0, map[string]string{"": "gemini-3-flash-preview"}}, {3, 5, map[string]string{"": "gemini-3.5-flash"}},
				{3, 6, map[string]string{"": "gemini-3.6-flash"}}, {3, 7, map[string]string{"": "gemini-3.7-flash"}},
				{3, 8, map[string]string{"": "gemini-3.8-flash"}},
			},
			"pro": {
				{2, 5, map[string]string{"": "gemini-2.5-pro"}}, {3, 0, map[string]string{"": "gemini-3-pro-preview"}},
				{3, 1, map[string]string{
					"": "gemini-3.1-pro-preview", "customtools": "gemini-3.1-pro-preview-customtools",
				}},
			},
			"flash-lite": {
				{2, 5, map[string]string{"": "gemini-2.5-flash-lite"}},
				{3, 1, map[string]string{"": "gemini-3.1-flash-lite-preview"}},
				{3, 5, map[string]string{"": "gemini-3.5-flash-lite"}},
			},
			"carbon":   {{4, 0, map[string]string{"": "gemini-4-carbon"}}},
			"hydrogen": {{4, 0, map[string]string{"": "gemini-4-hydrogen"}}},
			"neon":     {{4, 0, map[string]string{"": "gemini-4-neon"}}},
			"helium":   {{4, 0, map[string]string{"": "gemini-4-helium"}}},
		},
		products:   []string{"pro", "flash", "carbon", "hydrogen", "neon", "helium"},
		compounds:  map[string]string{"lite": "flash"},
		qualifiers: []string{"customtools"},
		stages:     []string{"preview"},
	},
	{
		prefix:      "gemma-",
		openWeights: true,
		lines: map[string][]generation{"": {
			{3, 0, map[string]string{"": "gemma-3-27b-it"}}, {4, 0, map[string]string{"": "gemma-4-26b-a4b-it"}},
		}},
		qualifiers: []string{"it"},
		sizes:      true,
	},
	{
		prefix: "gpt-",
		lines: map[string][]generation{
			"": {
				{5, 0, map[string]string{"": "gpt-5", "mini": "gpt-5-mini", "nano": "gpt-5-nano"}},
				{5, 1, map[string]string{"": "gpt-5.1"}},
				{5, 2, map[string]string{"": "gpt-5.2"}},
				{5, 4, map[string]string{"": "gpt-5.4", "mini": "gpt-5.4-mini", "nano": "gpt-5.4-nano"}},
				{5, 5, map[string]string{"": "gpt-5.5"}},
				{5, 6, map[string]string{"": "gpt-5.6"}},
				{6, 0, map[string]string{"": "gpt-6-sol"}},
				{6, 1, map[string]string{"": "gpt-6.1-sol"}},
				{6, 2, map[string]string{"": "gpt-6.2-sol"}},
			},
			"sol": {
				{5, 6, map[string]string{"": "gpt-5.6-sol"}},
				{6, 0, map[string]string{"": "gpt-6-sol"}},
				{6, 1, map[string]string{"": "gpt-6.1-sol"}},
				{6, 2, map[string]string{"": "gpt-6.2-sol"}},
			},
			"luna":  {{5, 6, map[string]string{"": "gpt-5.6-luna"}}, {6, 0, map[string]string{"": "gpt-6-luna"}}},
			"terra": {{5, 6, map[string]string{"": "gpt-5.6-terra"}}, {6, 1, map[string]string{"": "gpt-6.1-terra"}}},
			"astra": {
				{6, 0, map[string]string{"": "gpt-6-astra"}}, {6, 2, map[string]string{"": "gpt-6.2-astra"}},
				{6, 3, map[string]string{"": "gpt-6.3-astra"}},
			},
			"cyber": {{5, 6, map[string]string{"": "gpt-5.6-cyber"}}, {6, 2, map[string]string{"": "gpt-6.2-cyber"}}},
			"pro": {
				{5, 0, map[string]string{"": "gpt-5-pro"}}, {5, 2, map[string]string{"": "gpt-5.2-pro"}},
				{5, 4, map[string]string{"": "gpt-5.4-pro"}}, {5, 5, map[string]string{"": "gpt-5.5-pro"}},
			},
		},
		products:   []string{"sol", "luna", "terra", "astra", "cyber", "pro", "codex"},
		qualifiers: []string{"mini", "nano", "max"},
	},
	{
		prefix:      "glm-",
		openWeights: true,
		lines: map[string][]generation{"": {
			{4, 5, map[string]string{"": "glm-4.5", "air": "glm-4.5-air", "airx": "glm-4.5-airx", "x": "glm-4.5-x", "flash": "glm-4.5-flash"}},
			{4, 6, map[string]string{"": "glm-4.6"}},
			{4, 7, map[string]string{"": "glm-4.7", "flash": "glm-4.7-flash", "flashx": "glm-4.7-flashx"}},
			{5, 0, map[string]string{"": "glm-5", "turbo": "glm-5-turbo"}},
			{5, 1, map[string]string{"": "glm-5.1"}},
			{5, 2, map[string]string{"": "glm-5.2"}},
			{5, 3, map[string]string{"": "glm-5.3", "flash": "glm-5.3-flash", "flashx": "glm-5.3-flashx"}},
			{5, 4, map[string]string{"": "glm-5.4"}},
		}},
		qualifiers: []string{"air", "airx", "x", "flash", "flashx", "turbo"},
		stages:     []string{"preview", "fast", "prime"},
		dashMinor:  true,
	},
	{
		prefix:      "kimi-k",
		openWeights: true,
		lines: map[string][]generation{
			"": {
				{2, 0, map[string]string{"": "kimi-k2"}}, {2, 5, map[string]string{"": "kimi-k2.5"}},
				{2, 6, map[string]string{"": "kimi-k2.6"}}, {3, 0, map[string]string{"": "kimi-k3"}},
			},
			"thinking": {{2, 0, map[string]string{"": "kimi-k2-thinking"}}},
			"code":     {{2, 7, map[string]string{"": "kimi-k2.7-code"}}},
			"pro":      {{3, 1, map[string]string{"": "kimi-k3.1-pro"}}},
			"flash":    {{3, 2, map[string]string{"": "kimi-k3.2-flash"}}},
		},
		products: []string{"thinking", "code", "pro", "flash"},
		stages:   []string{"preview", "highspeed"},
	},
	{
		prefix:      "deepseek-v",
		openWeights: true,
		lines: map[string][]generation{"": {
			{3, 1, map[string]string{"": "deepseek-v3.1"}},
			{3, 2, map[string]string{"": "deepseek-v3.2"}},
			{4, 0, map[string]string{"pro": "deepseek-v4-pro", "flash": "deepseek-v4-flash"}},
			{4, 1, map[string]string{"": "deepseek-flash", "flash": "deepseek-v4.1-flash"}},
		}},
		qualifiers: []string{"pro", "flash"},
		stages:     []string{"preview", "exp"},
	},
	{
		prefix:      "minimax-m",
		openWeights: true,
		lines: map[string][]generation{
			"": {
				{2, 0, map[string]string{"": "minimax-m2"}}, {2, 1, map[string]string{"": "minimax-m2.1"}},
				{2, 5, map[string]string{"": "minimax-m2.5"}}, {2, 7, map[string]string{"": "minimax-m2.7"}},
				{3, 0, map[string]string{"": "minimax-m3"}},
				{4, 0, map[string]string{"": "minimax-m4"}},
			},
			"flash": {{3, 1, map[string]string{"": "minimax-m3.1-flash"}}},
		},
		products: []string{"flash", "her"},
		stages:   []string{"preview", "highspeed", "stable"},
	},
	{
		prefix:      "qwen",
		openWeights: true,
		lines: map[string][]generation{"": {
			{3, 0, map[string]string{"max": "qwen3-max"}},
			{3, 5, map[string]string{"plus": "qwen3.5-plus", "flash": "qwen3.5-flash"}},
			{3, 6, map[string]string{"max": "qwen3.6-max-preview", "plus": "qwen3.6-plus", "flash": "qwen3.6-flash"}},
			{3, 7, map[string]string{"max": "qwen3.7-max", "plus": "qwen3.7-plus", "flash": "qwen3.7-flash"}},
			{3, 8, map[string]string{"max": "qwen3.8-max", "flash": "qwen3.8-flash"}},
			{4, 0, map[string]string{"": "qwen4-35b-a3b", "max": "qwen4-max"}},
		}},
		products:   []string{"thinking", "instruct", "vl", "omni", "coder", "next"},
		qualifiers: []string{"max", "plus", "flash", "turbo"},
		stages:     []string{"preview"},
		sizes:      true,
	},
	{
		prefix: "mistral-",
		lines: map[string][]generation{
			"flash": {only(5, 0, "mistral-5-flash")},
			"nano":  {only(5, 0, "mistral-5-nano")},
		},
		products:  []string{"flash", "nano"},
		dashMinor: true,
	},
	{
		prefix:    "mistral-large-",
		lines:     map[string][]generation{"": {only(4, 0, "mistral-large-4")}},
		dashMinor: true,
	},
	{
		prefix: "grok-",
		lines: map[string][]generation{"": {
			only(4, 30, "grok-4.3"), only(4, 50, "grok-4.5"), only(4, 60, "grok-4.6"), only(4, 70, "grok-4.7"),
		}},
		products:     []string{"reasoning", "non", "multi", "agent", "fast", "code", "build", "mini"},
		decimalMinor: true,
	},
}

type parsedName struct {
	product, qualifier string
	major, minor       int
	dashMinor, sized   bool
	core               string
}

func (f *lineFamily) parse(name string) (parsedName, bool) {
	rest, ok := strings.CutPrefix(untagged(name), f.prefix)
	if !ok {
		return parsedName{}, false
	}
	tokens := strings.Split(rest, "-")
	major, minor, version, ok := f.version(tokens[0])
	if !ok {
		return parsedName{}, false
	}
	p := parsedName{major: major, minor: minor, sized: f.sizes}
	core := []string{f.prefix + version}
	inDate := false
	for i, token := range tokens[1:] {
		switch {
		case i == 0 && f.dashMinor && !strings.Contains(version, ".") && len(token) <= 2 && isDigits(token):
			p.minor, _ = strconv.Atoi(token)
			p.dashMinor = true
			core = append(core, token)
		case isDigits(token) && (len(token) >= 2 || inDate):
			inDate = true
		case token == "latest", slices.Contains(f.stages, token):
		case p.product == "" && slices.Contains(f.products, token):
			p.product = token
			core = append(core, token)
		case p.product != "" && f.compounds[token] == p.product:
			p.product += "-" + token
			core = append(core, token)
		case f.sizes && parameterCount.MatchString(strings.TrimPrefix(token, "e")),
			f.openWeights && slices.Contains(quantizations, token):
		case p.qualifier == "" && slices.Contains(f.qualifiers, token):
			p.qualifier = token
			core = append(core, token)
		default:
			return parsedName{}, false
		}
	}
	p.core = strings.Join(core, "-")
	return p, true
}

func untagged(name string) string {
	name, tag, tagged := strings.Cut(name, ":")
	if size, _, _ := strings.Cut(tag, "-"); tagged && parameterCount.MatchString(size) {
		return name + "-" + tag
	}
	return name
}

func (f *lineFamily) version(token string) (major, minor int, spelled string, ok bool) {
	spelled, hundredths := token, "00"
	if whole, fraction, dotted := strings.Cut(token, "."); f.decimalMinor && dotted {
		fraction = cmp.Or(strings.TrimRight(fraction, "0"), "0")
		spelled, hundredths = whole+"."+fraction, (fraction + "0")[:2]
	}
	major, minor, ok = parseVersion(spelled)
	if ok && f.decimalMinor {
		minor, _ = strconv.Atoi(hundredths)
	}
	return major, minor, spelled, ok
}

func (f *lineFamily) lists(version string) bool {
	major, minor, _, ok := f.version(version)
	for _, line := range f.lines {
		if _, listed, _ := nearest(line, major, minor); ok && listed {
			return true
		}
	}
	return false
}

func (f *lineFamily) follow(name string) (p parsedName, line []generation, g generation, listed, ok bool) {
	if p, ok = f.parse(name); !ok {
		return p, nil, g, false, false
	}
	if line, ok = f.lines[p.product]; !ok {
		return p, nil, g, false, false
	}
	g, listed, ok = nearest(line, p.major, p.minor)
	return p, line, g, listed, ok
}

// inherit returns the listed release a name reads as; inherited is false when the name only spells it otherwise.
func (f *lineFamily) inherit(name string) (documented string, inherited bool) {
	p, _, g, listed, ok := f.follow(name)
	if !ok {
		return "", false
	}
	documented = p.spell(g)
	release, parsed := f.parse(documented)
	if documented == "" || documented == name || release.core == p.core {
		return "", false
	}
	return documented, !listed || !parsed || release.product != p.product || release.qualifier != p.qualifier
}

func (p parsedName) spell(g generation) string {
	id := g.member(p.qualifier, p.sized)
	if !p.dashMinor {
		return id
	}
	return strings.Replace(id, fmt.Sprintf("%d.%d", g.major, g.minor), fmt.Sprintf("%d-%d", g.major, g.minor), 1)
}

func (g generation) member(qualifier string, sized bool) string {
	if id, ok := g.members[qualifier]; ok || qualifier == "" {
		return id
	}
	if id, ok := g.members[""]; ok && !sized {
		return id
	}
	for _, preferred := range []string{"max", "pro", "plus", "flash", ""} {
		if id, ok := g.members[preferred]; ok {
			return id
		}
	}
	return ""
}

var (
	parameterCount = regexp.MustCompile(`^a?\d+(\.\d+)?[bt]$`)
	quantizations  = []string{"fp8", "fp16", "bf16", "awq", "gptq", "int4", "int8", "gguf", "nvfp4"}
)

// parseVersion takes no two digits without a dot for a version: gpt-41 is GPT-4.1, not a
// release after every other.
func parseVersion(token string) (major, minor int, ok bool) {
	majorText, minorText, dotted := strings.Cut(token, ".")
	if len(majorText) > 2 || !isDigits(majorText) || dotted && !isDigits(minorText) || !dotted && len(majorText) > 1 {
		return 0, 0, false
	}
	major, _ = strconv.Atoi(majorText)
	if dotted {
		minor, _ = strconv.Atoi(minorText)
	}
	return major, minor, true
}

func newestAlias(bare string) string {
	untaggedName, _, _ := strings.Cut(bare, ":")
	family, ok := strings.CutSuffix(untaggedName, "-latest")
	if !ok {
		return bare
	}
	for i := range lineFamilies {
		stem, _, _ := strings.Cut(lineFamilies[i].prefix, "-")
		rest, ok := strings.CutPrefix(family, stem)
		if !ok || rest != "" && rest[0] != '-' {
			continue
		}
		if newest, ok := lineFamilies[i].newestRelease(stem, strings.FieldsFunc(rest, isDash)); ok {
			return newest
		}
	}
	return bare
}

func isDash(r rune) bool { return r == '-' }

func (f *lineFamily) newestRelease(stem string, selectors []string) (string, bool) {
	product, qualifier := "", ""
	major, minor, versioned := 0, 0, false
	for _, selector := range selectors {
		token, inPrefix := strings.CutPrefix(stem+"-"+selector, f.prefix)
		switch {
		case product == "" && slices.Contains(f.products, selector):
			product = selector
		case product != "" && f.compounds[selector] == product:
			product += "-" + selector
		case qualifier == "" && slices.Contains(f.qualifiers, selector):
			qualifier = selector
		case inPrefix && !versioned:
			if major, minor, _, versioned = f.version(token); !versioned {
				return "", false
			}
		default:
			return "", false
		}
	}
	line := slices.Clone(f.lines[product])
	slices.SortFunc(line, func(a, b generation) int { return compareVersions(b, a) })
	for _, g := range line {
		if id := g.members[qualifier]; id != "" && (!versioned || g.major == major && g.minor == minor) {
			return id, true
		}
	}
	return "", false
}

func listedRelease(model string) bool {
	_, bare := splitModelName(model)
	for i := range lineFamilies {
		if _, _, _, listed, ok := lineFamilies[i].follow(bare); ok && listed {
			return true
		}
	}
	return false
}

func inheritLine(bare string) (documented string, inherited bool) {
	for i := range lineFamilies {
		if documented, inherited = lineFamilies[i].inherit(bare); documented != "" {
			return documented, inherited
		}
	}
	return "", false
}

// InheritedOffWire is the disable a door sends for a model that inherits a
// refusal to switch thinking off: the wire of the newest release of its line that
// documents one, or OffOmit when none does.
func InheritedOffWire(model string, p Provider) OffWire {
	for _, release := range releasesBelow(model) {
		if off := ResolveOff(release, p); off != OffUnsupported {
			return off
		}
	}
	return OffOmit
}

func releasesBelow(model string) []string {
	documented, inherited := InheritedModel(model)
	if !inherited {
		return nil
	}
	_, bare := splitModelName(model)
	frame, framed := strings.CutSuffix(strings.ToLower(model), bare)
	if !framed {
		frame = model[:strings.LastIndex(model, "/")+1]
	}
	var below []string
	if tier, major, minor, ok := claudeVersion(documented); ok {
		line := claudeReleases[tier]
		g, _, _ := nearest(line, major, minor)
		for _, release := range atOrBelow(line, g) {
			below = append(below, frame+release.members[""])
		}
		return below
	}
	for i := range lineFamilies {
		p, line, g, _, ok := lineFamilies[i].follow(bare)
		if !ok {
			continue
		}
		p.dashMinor = p.dashMinor || strings.HasSuffix(frame, "zai-")
		for _, release := range atOrBelow(line, g) {
			if id := p.spell(release); id != "" {
				below = append(below, frame+id)
			}
		}
		break
	}
	return below
}
