package reasoning

import (
	"flag"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

var updateLineChanges = flag.Bool("update-line-changes", false,
	"rewrite testdata/line_changes.tsv from what the tables answer now")

var offWires = []string{
	"omit", "disable-claude", "zero-budget", "minimal-level", "effort-none", "disable-dashscope",
	"disable-thinking-object", "disable-think-bool", "between-tools-claude", "unsupported", "chat-template",
}

var providerNames = []string{"unknown", "anthropic", "bedrock", "openai", "google", "ollama"}

func readable(answer any, name string) (key, value string) {
	for p, provider := range providerNames {
		if rest, ok := strings.CutSuffix(name, fmt.Sprint("/", p)); ok {
			name = rest + "/" + provider
		}
	}
	if off, ok := answer.(OffWire); ok {
		return name, offWires[off]
	}
	return name, fmt.Sprint(answer)
}

func changedAnswers(release, followed string) []string {
	before, after := tableAnswers(followed), tableAnswers(release)
	type change struct{ answer, from, to string }
	hosts := map[change][]string{}
	for name := range after {
		_, from := readable(before[name], name)
		where, to := readable(after[name], name)
		if from == to {
			continue
		}
		answer, host, _ := strings.Cut(where, "/")
		key := change{answer, from, to}
		hosts[key] = append(hosts[key], host)
	}
	rows := make([]string, 0, len(hosts))
	for c, on := range hosts {
		slices.Sort(on)
		rows = append(rows, strings.Join([]string{release, followed, c.answer, strings.Join(on, ","), c.from, c.to}, "\t"))
	}
	slices.Sort(rows)
	return rows
}

func lineChanges() []string {
	var rows []string
	compared := map[[2]string]bool{}
	compare := func(line []generation, sized bool) {
		line = slices.Clone(line)
		slices.SortFunc(line, compareVersions)
		for i := 1; i < len(line); i++ {
			for _, qualifier := range slices.Sorted(maps.Keys(line[i].members)) {
				followed := line[i-1].member(qualifier, sized)
				if pair := [2]string{line[i].members[qualifier], followed}; followed != "" && !compared[pair] {
					compared[pair] = true
					rows = append(rows, changedAnswers(pair[0], pair[1])...)
				}
			}
		}
	}
	for i := range lineFamilies {
		for _, product := range slices.Sorted(maps.Keys(lineFamilies[i].lines)) {
			compare(lineFamilies[i].lines[product], lineFamilies[i].sizes)
		}
	}
	for _, tier := range slices.Sorted(maps.Keys(claudeReleases)) {
		compare(claudeReleases[tier], false)
	}
	return rows
}

func TestAListedReleaseDiffersFromTheOneBeforeItOnlyAsRecorded(t *testing.T) {
	const header = "release\tfollowed\tanswer\twhere\tbefore\tafter"
	path := filepath.Join("testdata", "line_changes.tsv")
	now := strings.Join(append([]string{header}, lineChanges()...), "\n") + "\n"
	if *updateLineChanges {
		require.NoError(t, os.WriteFile(path, []byte(now), 0o600))
		return
	}
	recorded, err := os.ReadFile(path)
	require.NoError(t, err)
	require.Equal(t, string(recorded), now, "a release listed in lines.go stops inheriting: every row that changes here is a line of the "+
		"vendor's documentation, or a table that has to learn the release; then run this test with -update-line-changes")
}
