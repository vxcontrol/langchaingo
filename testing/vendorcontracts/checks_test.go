package vendorcontracts

import (
	"cmp"
	"fmt"
	"slices"
	"sort"
	"strings"

	"github.com/vxcontrol/langchaingo/llms"
)

const lost = "on the wire or named by a warning"

func checkThinking(f *findings, c *contract, a ask, o outcome, sent exchange) {
	checkOff(f, c, a, o, sent)
	path, level := effortOnWire(sent.body)
	checkEffortField(f, c, a, path, level)
	switch {
	case a.effort != "" && a.budget > 0:
		_, tokens := budgetOnWire(sent.body)
		if (level != string(a.effort) || tokens != a.budget) && !o.warned("WithReasoning") {
			f.add(a.String(), "the effort and the budget, each "+lost, "%s, no warning", thinkingFields(sent.body))
		}
	case a.effort != "":
		checkEffort(f, c, a, o, sent, level)
	}
	checkBudget(f, c, a, o, sent)
}

func checkOff(f *findings, c *contract, a ask, o outcome, sent exchange) {
	option := "WithReasoningDisabled"
	if !a.off {
		for _, form := range knownOffForms() {
			if matches(sent.body, form) && c.mode(a) != "off" && !o.warned("WithReasoning", "WithTools", "WithToolChoice") {
				f.add(a.String(), "thinking left as the caller set it", "%s=%s", form.path, form.value)
			}
		}
		return
	}
	if c.off == nil {
		return
	}
	var documented []string
	for _, form := range c.off {
		switch form.kind {
		case "refuse":
			documented = append(documented, "a typed error and no request")
		case "absent":
			documented = append(documented, "no thinking field")
			path, _ := effortOnWire(sent.body)
			budget, _ := budgetOnWire(sent.body)
			if path == "" && budget == "" && !thinkingSwitchedOn(sent.body) {
				return
			}
		default:
			documented = append(documented, form.path+"="+form.value)
			if !matches(sent.body, form) {
				continue
			}
			if form.floor && !o.warned(option, "WithReasoning") {
				f.add(option, "a warning that the model still thinks at "+form.value, "no warning")
			}
			return
		}
	}
	f.add(option, strings.Join(documented, " or "), "%s", thinkingFields(sent.body))
}

func thinkingSwitchedOn(body map[string]any) bool {
	for _, path := range []string{"thinking.type", "additionalModelRequestFields.thinking.type"} {
		if kind := textAt(body, path); kind == "enabled" || kind == "adaptive" {
			return true
		}
	}
	return textAt(body, "enable_thinking") == "true"
}

func checkEffortField(f *findings, c *contract, a ask, path, level string) {
	if path == "" || c.effort.kind == silent {
		return
	}
	option := a.String()
	switch {
	case c.effort.kind == "none":
		f.add(option, "no effort field: the vendor documents none", "%s=%s", path, level)
	case path != c.effort.path:
		f.add(option, "the effort in "+c.effort.path, "%s=%s", path, level)
	case !slices.Contains(c.effort.accepted, level) && !slices.Contains(c.effort.disputed, level) && !a.off:
		f.add(option, path+" one of "+strings.Join(c.effort.accepted, ", "), "%s", level)
	}
}

func checkEffort(f *findings, c *contract, a ask, o outcome, sent exchange, level string) {
	asked, option := string(a.effort), a.thinkingOption()
	warned := o.warned("WithReasoning", "WithAdaptiveReasoning")
	budgetPath, budget := budgetOnWire(sent.body)
	if c.effort.kind != "levels" || !slices.Contains(c.effort.accepted, asked) {
		if level != asked && !warned {
			f.add(option, lost, "%s, no warning", thinkingFields(sent.body))
		}
		return
	}
	switch {
	case level == asked:
	case level != "" && level == c.effort.same[asked]:
		if !warned {
			f.add(option, "the level unchanged, or a warning", "%s without a warning", level)
		}
	case level == "" && budget > 0 && warned:
	default:
		got := thinkingFields(sent.body)
		if budgetPath != "" && !warned {
			got += " without a warning"
		}
		f.add(option, c.effort.path+"="+asked, "%s", got)
	}
}

func checkBudget(f *findings, c *contract, a ask, o outcome, sent exchange) {
	path, tokens := budgetOnWire(sent.body)
	if tokens != 0 && c.budget.kind == no {
		f.add(a.String(), "no token budget: the vendor rejects it", "%s=%d", path, tokens)
	}
	if a.budget == 0 || a.effort != "" {
		return
	}
	option := a.thinkingOption()
	warned := o.warned("WithReasoning")
	switch c.budget.kind {
	case "span":
		want := min(max(a.budget, c.budget.min), c.budget.max)
		if path != c.budget.path || tokens != want {
			f.add(option, fmt.Sprintf("%s=%d", c.budget.path, want), "%s", thinkingFields(sent.body))
		}
	default:
		if tokens != a.budget && !warned {
			f.add(option, lost, "%s, no warning", thinkingFields(sent.body))
		}
	}
}

func checkSampling(f *findings, c *contract, a ask, o outcome, sent exchange) {
	temperature, topP := samplingOnWire(sent.body)
	temperatureRule, topPRule := c.spans(a)
	either := c.sampling.notBoth && a.temperature > 0 && a.topP > 0
	checkSpan(f, "WithTemperature", temperatureRule, a.temperature, temperature, either, a, o)
	checkSpan(f, "WithTopP", topPRule, a.topP, topP, either, a, o)
	if c.sampling.notBoth && temperature != nil && topP != nil {
		f.add(a.String(), "temperature or top_p, never both", "temperature=%g, top_p=%g", *temperature, *topP)
	}
}

func checkSpan(f *findings, option string, rule span, asked float64, sent *float64, either bool, a ask, o outcome) {
	on := ""
	if thinking := a.thinkingOption(); thinking != "" {
		on = " with " + thinking
	}
	label := a.String()
	if asked == 0 && sent != nil {
		label = "unasked " + option + on
	}
	wire := "nothing"
	if sent != nil {
		wire = fmt.Sprintf("%g", *sent)
	}
	switch {
	case rule.kind == no && sent != nil:
		f.add(label, "not sent: the vendor rejects it", "%s", wire)
		return
	case rule.kind == "range" && !rule.soft && sent != nil && (*sent < rule.min || *sent > rule.max):
		f.add(label, fmt.Sprintf("a value from %g to %g", rule.min, rule.max), "%s", wire)
		return
	case asked == 0:
		return
	}
	unchanged := sent != nil && *sent == asked
	inside := rule.kind == "range" && asked >= rule.min && asked <= rule.max && !either
	switch {
	case unchanged:
	case inside:
		f.add(label, "the value unchanged: the vendor takes it", "%s", wire)
	case !o.warned(option):
		f.add(label, lost, "%s, no warning", wire)
	}
}

func checkStop(f *findings, c *contract, a ask, o outcome, sent exchange) {
	words := stopOnWire(sent.body)
	option := fmt.Sprintf("WithStopWords(%d)", len(a.stop))
	if thinking := a.thinkingOption(); thinking != "" {
		option += " with " + thinking
	}
	switch {
	case c.stop.kind == no && len(words) > 0:
		f.add(option, "not sent: the vendor rejects it", "%q", words)
	case c.stop.max > 0 && len(words) > c.stop.max:
		f.add(option, fmt.Sprintf("at most %d stop words", c.stop.max), "%q", words)
	case a.stop == nil || slices.Equal(words, a.stop):
	case c.stop.kind == yes && (c.stop.max == 0 || len(a.stop) <= c.stop.max):
		f.add(option, "the stop words unchanged: the vendor takes them", "%q", words)
	case !o.warned("WithStopWords"):
		f.add(option, lost, "%q, no warning", words)
	}
}

func checkTools(f *findings, c *contract, a ask, o outcome, sent exchange) {
	if !a.tools {
		return
	}
	option, rule := a.String(), c.tool(a)
	if slices.ContainsFunc(knownOffForms(), func(form offForm) bool { return matches(sent.body, form) }) {
		rule = c.tool(ask{off: true})
	}
	if rule.noTools {
		f.add(option, "another API: "+sent.api+" takes no function tools here", "%s", sent.path)
		return
	}
	if !toolsOnWire(sent.body) && !o.warned("WithTools") {
		f.add(option, "the tools "+lost, "neither")
	}
	if need := c.withTools; need != nil && o.streamed && !matches(sent.body, *need) {
		f.add(option, need.path+"="+need.value+" beside the tools: the vendor returns no tool call without it", "%s",
			cmp.Or(textAt(sent.body, need.path), "nothing"))
	}
	if a.force == "" {
		return
	}
	cell := rule.any
	if a.force == "named" {
		cell = rule.named
	}
	choice := choiceOnWire(sent.body)
	switch {
	case cell == no:
		f.add(option, "a typed error and no request: the vendor rejects the choice", "sent with tool_choice %q", choice)
	case choice == a.force:
	case cell == yes:
		f.add(option, "the forced choice on the wire: the vendor takes it", "tool_choice %q", choice)
	case !o.warned("WithToolChoice"):
		f.add(option, "the forced choice "+lost, "tool_choice %q, no warning", choice)
	}
}

func checkFormat(f *findings, c *contract, a ask, o outcome, sent exchange) {
	format := formatOnWire(sent.body)
	object, schema := c.format(a, o.streamed, c.jsonObject), c.format(a, o.streamed, c.jsonSchema)
	if format == "json_object" && object == no || format == "json_schema" && schema == no {
		f.add(a.String(), "no "+format+": the vendor does not take it here", "%s", format)
		return
	}
	switch {
	case a.schema && schema == no:
		f.add(a.String(), "a typed error and no request: the vendor takes no schema here", "sent with format %q", format)
	case a.schema && format != "json_schema" && (schema == yes || !o.warned("WithStructuredOutput")):
		f.add(a.String(), "the schema on the wire", "format %q", format)
	case a.json && format == "" && (object == yes || !o.warned("WithJSONMode")):
		f.add(a.String(), "the JSON mode "+lost, "neither")
	case !a.json && !a.schema && format != "":
		f.add(a.String(), "no answer format", "%s", format)
	}
}

func checkLimit(f *findings, c *contract, a ask, o outcome, sent exchange) {
	if c.limit.kind == silent {
		return
	}
	limits := limitsOnWire(sent.body)
	fields := make([]string, 0, len(limits))
	for field, value := range limits {
		fields = append(fields, fmt.Sprintf("%s=%d", field, value))
		if !slices.Contains(c.limit.fields, field) {
			f.add(a.String(), "the limit in "+strings.Join(c.limit.fields, " or "), "%s=%d", field, value)
			return
		}
		if ceiling := c.limit.unstreamed; ceiling > 0 && !o.streamed && value > ceiling {
			f.add(a.String(), fmt.Sprintf("at most %d without streaming", ceiling), "%s=%d", field, value)
			return
		}
	}
	if a.maxTokens == 0 || slices.Contains(mapValues(limits), a.maxTokens) || o.warned("WithMaxTokens") {
		return
	}
	sort.Strings(fields)
	f.add(a.String(), fmt.Sprintf("%s=%d", strings.Join(c.limit.fields, " or "), a.maxTokens), "%s", strings.Join(fields, ", "))
}

func mapValues(limits map[string]int) []int {
	values := make([]int, 0, len(limits))
	for _, value := range limits {
		values = append(values, value)
	}
	return values
}

func checkNever(f *findings, c *contract, a ask, sent exchange) {
	effortPath, level := effortOnWire(sent.body)
	budgetPath, tokens := budgetOnWire(sent.body)
	if slices.Contains(c.never, "effort+budget") && effortPath != "" && budgetPath != "" {
		f.add(a.String(), "an effort or a budget: the vendor rejects both at once", "%s=%s with %s=%d",
			effortPath, level, budgetPath, tokens)
	}
	for _, path := range c.never {
		if value, ok := valueAt(sent.body, path); ok {
			f.add(path, "not sent: the vendor rejects it", "%s", jsonText(value))
		}
	}
}

func checkReplay(f *findings, c *contract, sent exchange) {
	const option = "earlier reasoning"
	if c.replay == silent {
		return
	}
	found := append(pathsOf(sent.body, thoughtText, ""), pathsOf(sent.body, thoughtSeal, "")...)
	if c.replay == "strip" {
		if len(found) > 0 {
			f.add(option, "not sent back: the vendor fails on it", "%s", strings.Join(found, ", "))
		}
		return
	}
	if !slices.Contains(found, c.replay) {
		got := "nowhere"
		if len(found) > 0 {
			got = strings.Join(found, ", ")
		}
		f.add(option, "back in "+c.replay, "%s", got)
	}
}

func checkToolTurn(f *findings, sent exchange) {
	if !strings.Contains(sent.raw, "Oslo") || !strings.Contains(sent.raw, toolName) {
		f.add("history", "the earlier tool call", "it is missing")
	}
	if !strings.Contains(sent.raw, toolResult) {
		f.add("history", "the tool result", "it is missing")
	}
}

func efforts() []llms.ReasoningEffort {
	return []llms.ReasoningEffort{
		llms.ReasoningMinimal, llms.ReasoningLow, llms.ReasoningMedium,
		llms.ReasoningHigh, llms.ReasoningXHigh, llms.ReasoningMax,
	}
}
