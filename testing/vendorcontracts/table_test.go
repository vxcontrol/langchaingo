package vendorcontracts

import (
	"bufio"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

const (
	silent = "silent"
	yes    = "yes"
	no     = "no"
)

// contract is one row of testdata/contracts.tsv: what one vendor documents for
// one model on one of its APIs. A silent cell is never asserted.
type contract struct {
	door, host, model, api string

	thinks     string
	off        []offForm
	effort     effortRule
	budget     budgetRule
	sampling   samplingRule
	stop       stopRule
	forced     map[string]toolRule
	jsonObject string
	jsonSchema string
	limit      limitRule
	withTools  *offForm
	replay     string
	never      []string
	card       []string
	source     string
}

type offForm struct {
	kind  string
	floor bool
	path  string
	value string
}

type effortRule struct {
	kind     string
	path     string
	accepted []string
	disputed []string
	same     map[string]string
}

type budgetRule struct {
	kind     string
	path     string
	min, max int
}

type span struct {
	kind     string
	soft     bool
	min, max float64
}

type samplingRule struct {
	kind              string
	temperature, topP map[string]span
	notBoth           bool
}

type stopRule struct {
	kind string
	max  int
}

type toolRule struct {
	noTools    bool
	any, named string
}

type limitRule struct {
	kind       string
	fields     []string
	unstreamed int
}

func loadContracts(t *testing.T) []*contract {
	t.Helper()

	file, err := os.Open(filepath.Join("testdata", "contracts.tsv"))
	require.NoError(t, err)
	defer file.Close()

	scanner := bufio.NewScanner(file)
	require.True(t, scanner.Scan(), "the table has no header")
	header := strings.Split(scanner.Text(), "\t")

	var rows []*contract
	seen := make(map[string]int)
	for line := 2; scanner.Scan(); line++ {
		cells := strings.Split(scanner.Text(), "\t")
		require.Len(t, cells, len(header), "line %d", line)
		cell := make(map[string]string, len(header))
		for i, name := range header {
			cell[name] = cells[i]
		}
		row, err := parseContract(cell)
		require.NoError(t, err, "line %d", line)
		key := row.door + row.host + row.model + row.api
		require.Zero(t, seen[key], "line %d repeats line %d", line, seen[key])
		seen[key] = line
		rows = append(rows, row)
	}
	require.NoError(t, scanner.Err())
	return rows
}

func parseContract(cell map[string]string) (*contract, error) {
	row := &contract{
		door: cell["door"], host: cell["host"], model: cell["model"], api: cell["api"],
		thinks: cell["thinks"], jsonObject: cell["json_object"], jsonSchema: cell["json_schema"],
		replay: cell["replay"], source: cell["source"],
	}
	if cell["never"] != "-" {
		row.never = strings.Split(cell["never"], ",")
	}
	if efforts, ok := strings.CutPrefix(cell["model_card"], "reasoning_efforts="); ok {
		row.card = strings.Split(efforts, ",")
	}
	if row.source == "" || row.source == "-" {
		return nil, fmt.Errorf("%s on %s names no source", row.model, row.host)
	}
	if path, value, ok := strings.Cut(cell["with_tools"], "="); ok {
		row.withTools = &offForm{kind: "wire", path: path, value: value}
	}
	var err error
	if row.off, err = parseOff(cell["off"]); err != nil {
		return nil, err
	}
	if row.effort, err = parseEffort(cell["effort"]); err != nil {
		return nil, err
	}
	if row.budget, err = parseBudget(cell["budget"]); err != nil {
		return nil, err
	}
	if row.sampling, err = parseSampling(cell["sampling"]); err != nil {
		return nil, err
	}
	if row.stop, err = parseStop(cell["stop"]); err != nil {
		return nil, err
	}
	if row.forced, err = parseForced(cell["forced_tool"]); err != nil {
		return nil, err
	}
	if row.limit, err = parseLimit(cell["limit"]); err != nil {
		return nil, err
	}
	for _, format := range []string{row.jsonObject, row.jsonSchema} {
		if !slices.Contains([]string{silent, yes, no, "off-only", "unstreamed"}, format) {
			return nil, fmt.Errorf("unknown format cell %q", format)
		}
	}
	if !slices.Contains([]string{silent, "always", "default", "optional", "never"}, row.thinks) {
		return nil, fmt.Errorf("unknown thinks cell %q", row.thinks)
	}
	return row, nil
}

func parseOff(text string) ([]offForm, error) {
	if text == silent {
		return nil, nil
	}
	var forms []offForm
	for _, part := range strings.Split(text, " | ") {
		if part == "refuse" || part == "absent" {
			forms = append(forms, offForm{kind: part})
			continue
		}
		rest, floor := strings.CutPrefix(part, "floor ")
		path, value, ok := strings.Cut(rest, "=")
		if !ok {
			return nil, fmt.Errorf("unknown off cell %q", part)
		}
		forms = append(forms, offForm{kind: "wire", floor: floor, path: path, value: value})
	}
	return forms, nil
}

func parseEffort(text string) (effortRule, error) {
	if text == silent || text == "none" {
		return effortRule{kind: text}, nil
	}
	parts := strings.Split(text, ";")
	path, levels, ok := strings.Cut(parts[0], "=")
	if !ok {
		return effortRule{}, fmt.Errorf("unknown effort cell %q", text)
	}
	rule := effortRule{kind: "levels", path: path, same: make(map[string]string)}
	for _, level := range strings.Split(levels, ",") {
		if disputed, ok := strings.CutPrefix(level, "?"); ok {
			rule.disputed = append(rule.disputed, disputed)
			continue
		}
		rule.accepted = append(rule.accepted, level)
	}
	for _, part := range parts[1:] {
		from, to, ok := strings.Cut(part, ">")
		if !ok {
			return effortRule{}, fmt.Errorf("unknown effort mapping %q", part)
		}
		rule.same[from] = to
	}
	return rule, nil
}

func parseBudget(text string) (budgetRule, error) {
	if text == silent || text == no || text == "ignored" {
		return budgetRule{kind: text}, nil
	}
	if path, ok := strings.CutPrefix(text, "legacy "); ok {
		return budgetRule{kind: "legacy", path: path}, nil
	}
	path, limits, ok := strings.Cut(text, "=")
	low, high, isSpan := strings.Cut(limits, "..")
	if !ok || !isSpan {
		return budgetRule{}, fmt.Errorf("unknown budget cell %q", text)
	}
	rule := budgetRule{kind: "span", path: path}
	var err error
	if rule.min, err = strconv.Atoi(low); err != nil {
		return budgetRule{}, err
	}
	rule.max, err = strconv.Atoi(high)
	return rule, err
}

func parseSampling(text string) (samplingRule, error) {
	if text == silent {
		return samplingRule{kind: silent}, nil
	}
	rule := samplingRule{kind: "modes", temperature: make(map[string]span), topP: make(map[string]span)}
	for _, part := range strings.Split(text, ";") {
		if part == "!both" {
			rule.notBoth = true
			continue
		}
		mode, pair, ok := strings.Cut(part, ":")
		temperature, topP, isPair := strings.Cut(pair, ",")
		if !ok || !isPair {
			return samplingRule{}, fmt.Errorf("unknown sampling cell %q", part)
		}
		var err error
		if rule.temperature[mode], err = parseSpan(temperature); err != nil {
			return samplingRule{}, err
		}
		if rule.topP[mode], err = parseSpan(topP); err != nil {
			return samplingRule{}, err
		}
	}
	return rule, nil
}

func parseSpan(text string) (span, error) {
	if text == silent || text == no || text == "ignored" {
		return span{kind: text}, nil
	}
	rest, soft := strings.CutPrefix(text, "~")
	low, high, ok := strings.Cut(rest, "..")
	if !ok {
		return span{}, fmt.Errorf("unknown range %q", text)
	}
	rule := span{kind: "range", soft: soft}
	var err error
	if rule.min, err = strconv.ParseFloat(low, 64); err != nil {
		return span{}, err
	}
	rule.max, err = strconv.ParseFloat(high, 64)
	return rule, err
}

func parseStop(text string) (stopRule, error) {
	kind, most, limited := strings.Cut(text, "<=")
	if !slices.Contains([]string{silent, yes, no}, kind) {
		return stopRule{}, fmt.Errorf("unknown stop cell %q", text)
	}
	rule := stopRule{kind: kind}
	var err error
	if limited {
		rule.max, err = strconv.Atoi(most)
	}
	return rule, err
}

func parseForced(text string) (map[string]toolRule, error) {
	rules := make(map[string]toolRule)
	if text == silent {
		return rules, nil
	}
	for _, part := range strings.Split(text, ";") {
		mode, pair, ok := strings.Cut(part, ":")
		if !ok {
			return nil, fmt.Errorf("unknown tool cell %q", part)
		}
		if pair == "no-tools" {
			rules[mode] = toolRule{noTools: true}
			continue
		}
		anyTool, named, ok := strings.Cut(pair, ",")
		if !ok {
			return nil, fmt.Errorf("unknown tool cell %q", part)
		}
		rules[mode] = toolRule{any: anyTool, named: named}
	}
	return rules, nil
}

func parseLimit(text string) (limitRule, error) {
	if text == silent {
		return limitRule{kind: silent}, nil
	}
	rule := limitRule{kind: "fields"}
	fields, ceiling, capped := strings.Cut(text, "<=")
	rule.fields = strings.Split(fields, "|")
	if !capped {
		return rule, nil
	}
	most, ok := strings.CutSuffix(ceiling, " unstreamed")
	if !ok {
		return limitRule{}, fmt.Errorf("unknown limit cell %q", text)
	}
	var err error
	rule.unstreamed, err = strconv.Atoi(most)
	return rule, err
}

type subject struct {
	door, host, model string
	apis              map[string]*contract
}

func (s *subject) name() string {
	return s.door + "/" + strings.ReplaceAll(s.host, "/", "|") + "/" + strings.ReplaceAll(s.model, "/", "|")
}

func (s *subject) any() *contract {
	for _, api := range []string{"chat", "responses"} {
		if c := s.apis[api]; c != nil {
			return c
		}
	}
	for _, c := range s.apis {
		return c
	}
	return nil
}

func subjectsOf(rows []*contract) []*subject {
	var subjects []*subject
	byKey := make(map[string]*subject)
	for _, row := range rows {
		key := row.door + " " + row.host + " " + row.model
		s := byKey[key]
		if s == nil {
			s = &subject{door: row.door, host: row.host, model: row.model, apis: make(map[string]*contract)}
			byKey[key] = s
			subjects = append(subjects, s)
		}
		s.apis[row.api] = row
	}
	return subjects
}
