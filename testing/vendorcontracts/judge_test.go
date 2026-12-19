package vendorcontracts

import (
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

type ask struct {
	off       bool
	effort    llms.ReasoningEffort
	adaptive  bool
	budget    int
	maxTokens int

	temperature, topP float64
	stop              []string

	tools  bool
	force  string
	json   bool
	schema bool

	history bool
}

func (a ask) thinkingOption() string {
	switch {
	case a.off:
		return "WithReasoningDisabled"
	case a.adaptive:
		return "WithAdaptiveReasoning(" + string(a.effort) + ")"
	case a.effort != "" && a.budget > 0:
		return "WithReasoning(" + string(a.effort) + ", " + strconv.Itoa(a.budget) + " tokens)"
	case a.effort != "":
		return "WithReasoning(" + string(a.effort) + ")"
	case a.budget > 0:
		return "WithReasoning(" + strconv.Itoa(a.budget) + " tokens)"
	}
	return ""
}

func (a ask) String() string {
	var parts []string
	add := func(set bool, format string, args ...any) {
		if set {
			parts = append(parts, fmt.Sprintf(format, args...))
		}
	}
	add(a.thinkingOption() != "", "%s", a.thinkingOption())
	add(a.maxTokens > 0, "WithMaxTokens(%d)", a.maxTokens)
	add(a.temperature > 0, "WithTemperature(%g)", a.temperature)
	add(a.topP > 0, "WithTopP(%g)", a.topP)
	add(a.stop != nil, "WithStopWords(%d)", len(a.stop))
	add(a.tools, "WithTools")
	add(a.force != "", "WithToolChoice(%s)", a.force)
	add(a.json, "WithJSONMode")
	add(a.schema, "WithStructuredOutput")
	add(a.history, "a tool turn in the history")
	if len(parts) == 0 {
		return "no options"
	}
	return strings.Join(parts, "+")
}

type outcome struct {
	streamed bool
	sent     []exchange
	lookups  []string
	warnings []llms.Warning
	err      error
}

func (o outcome) warned(options ...string) bool {
	return slices.ContainsFunc(o.warnings, func(w llms.Warning) bool { return slices.Contains(options, w.Option) })
}

func isTyped(err error) bool {
	for _, target := range []any{
		new(*reasoning.ErrReasoningOffUnsupported), new(*reasoning.ErrStopWordsUnsupported),
		new(*reasoning.ErrThinkingBudgetUnsupported), new(*reasoning.ErrEffortWithTools),
		new(*reasoning.ErrFunctionCallingUnsupported),
		new(*reasoning.ErrChatToolsUnsupported), new(*reasoning.ErrForcedToolUseWithThinking),
		new(*reasoning.ErrForcedToolChoiceUnsupported), new(*reasoning.ErrEffortHasNoBudget),
		new(*reasoning.ErrThinkingRequiresStream), new(*llms.ErrStructuredOutputUnsupported),
		new(*llms.ErrStructuredOutputConflict), new(*llms.Error),
	} {
		if errors.As(err, target) {
			return true
		}
	}
	return false
}

type verdict int

const (
	accepts verdict = iota
	unknown
	rejects
)

func (c *contract) mode(a ask) string {
	switch {
	case a.off:
		return "off"
	case c.thinks == "never":
		return "off"
	case a.budget > 0:
		return "budget"
	case a.effort != "":
		return "on"
	case c.thinks == silent:
		return ""
	case c.thinks == "optional":
		return "off"
	}
	return "on"
}

func pick[T any](cells map[string]T, mode string) (T, bool) {
	if cell, ok := cells[mode]; ok {
		return cell, true
	}
	if mode == "budget" || mode == "high" {
		cell, ok := cells["on"]
		return cell, ok
	}
	var none T
	return none, false
}

func (c *contract) spans(a ask) (temperature, topP span) {
	silentSpan := span{kind: silent}
	if c.sampling.kind == silent {
		return silentSpan, silentSpan
	}
	mode := c.mode(a)
	if mode == "on" && a.effort == llms.ReasoningHigh {
		mode = "high"
	}
	temperature, ok := pick(c.sampling.temperature, mode)
	if !ok {
		return silentSpan, silentSpan
	}
	topP, _ = pick(c.sampling.topP, mode)
	return temperature, topP
}

func (c *contract) format(a ask, streamed bool, cell string) string {
	switch cell {
	case "off-only":
		switch c.mode(a) {
		case "off":
			return yes
		case "":
			return silent
		}
		return no
	case "unstreamed":
		if streamed {
			return no
		}
		return yes
	}
	return cell
}

func (c *contract) tool(a ask) toolRule {
	if rule, ok := c.forced["adaptive"]; ok && a.adaptive {
		return rule
	}
	rule, ok := pick(c.forced, c.mode(a))
	if !ok {
		return toolRule{any: silent, named: silent}
	}
	return rule
}

func (c *contract) takes(a ask, streamed bool) verdict {
	worst := accepts
	see := func(cell string) {
		switch cell {
		case no:
			worst = rejects
		case silent:
			worst = max(worst, unknown)
		}
	}
	c.seeThinking(a, streamed, see)
	if a.temperature > 0 || a.topP > 0 {
		temperature, topP := c.spans(a)
		see(temperature.verdict(a.temperature))
		see(topP.verdict(a.topP))
	}
	if a.stop != nil {
		see(c.stop.kind)
		if c.stop.max > 0 && len(a.stop) > c.stop.max {
			see(no)
		}
	}
	if a.tools {
		rule := c.tool(a)
		switch {
		case rule.noTools:
			see(no)
		case a.force == "any":
			see(rule.any)
		case a.force == "named":
			see(rule.named)
		}
	}
	if a.json {
		see(c.format(a, streamed, c.jsonObject))
	}
	if a.schema {
		see(c.format(a, streamed, c.jsonSchema))
	}
	return worst
}

func (c *contract) seeThinking(a ask, streamed bool, see func(string)) {
	if a.off {
		switch {
		case c.off == nil:
			see(silent)
		case slices.ContainsFunc(c.off, func(f offForm) bool { return f.kind == "refuse" }):
			see(no)
		}
	}
	if a.effort != "" && a.budget > 0 {
		see(silent)
		return
	}
	if a.effort != "" {
		switch {
		case c.effort.kind != "levels":
			see(silent)
		case !slices.Contains(c.effort.accepted, string(a.effort)):
			see(no)
		}
	}
	if a.budget > 0 {
		switch c.budget.kind {
		case no:
			see(no)
		case "span", "legacy":
		default:
			see(silent)
		}
	}
	if !streamed && c.mode(a) != "off" && slices.Contains(c.never, "unstreamed-thinking") {
		see(no)
	}
}

func (s span) verdict(value float64) string {
	if value == 0 || s.kind == "ignored" || s.soft {
		return yes
	}
	if s.kind == "range" && (value < s.min || value > s.max) {
		return no
	}
	if s.kind == "range" {
		return yes
	}
	return s.kind
}

type problem struct {
	option, want, got string
}

type findings struct {
	items []problem
}

func (f *findings) add(option, want, got string, args ...any) {
	f.items = append(f.items, problem{option, want, fmt.Sprintf(got, args...)})
}

func judge(s *subject, a ask, o outcome) (*contract, []problem) {
	var f findings
	if len(o.sent) == 0 {
		return s.any(), judgeRefusal(s, a, o)
	}
	if len(o.sent) > 1 {
		f.add("request", "one request", "%d requests", len(o.sent))
	}
	sent := o.sent[len(o.sent)-1]
	if o.err != nil {
		f.add("request", "an answer to a request the stand-in served", "error after it: %v", o.err)
	}
	c := s.apis[sent.api]
	if c == nil {
		f.add("endpoint", "an API the vendor documents for the model", "%s", sent.path)
		return s.any(), f.items
	}
	checkThinking(&f, c, a, o, sent)
	checkSampling(&f, c, a, o, sent)
	checkStop(&f, c, a, o, sent)
	checkTools(&f, c, a, o, sent)
	checkFormat(&f, c, a, o, sent)
	checkLimit(&f, c, a, o, sent)
	checkNever(&f, c, a, sent)
	if mode := c.mode(a); slices.Contains(c.never, "unstreamed-thinking") && !o.streamed && mode != "off" && mode != "" {
		f.add("thinking without streaming", "a typed error and no request: the vendor serves it only streamed", "a request")
	}
	return c, f.items
}

func judgeRefusal(s *subject, a ask, o outcome) []problem {
	var f findings
	if o.err == nil {
		f.add("request", "a request or an error", "neither")
		return f.items
	}
	best := rejects
	for _, c := range s.apis {
		best = min(best, c.takes(a, o.streamed))
	}
	switch {
	case best == accepts:
		f.add(a.String(), "a request: the vendor documents every option", "refused: %v", o.err)
	case !isTyped(o.err):
		f.add(a.String(), "a typed error", "%T: %v", o.err, o.err)
	}
	return f.items
}
