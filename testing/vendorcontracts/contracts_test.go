package vendorcontracts

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

const toolResult = "clear, 4 degrees"

func schemaConfig() llms.StructuredOutputConfig {
	return llms.StructuredOutputConfig{Name: "answer", Schema: json.RawMessage(
		`{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"],"additionalProperties":false}`)}
}

func lookupTool() []llms.Tool {
	return []llms.Tool{{Type: "function", Function: &llms.FunctionDefinition{
		Name: toolName, Description: "Looks a city up",
		Parameters: map[string]any{
			"type": "object", "properties": map[string]any{"city": map[string]any{"type": "string"}},
			"required": []string{"city"},
		},
	}}}
}

func (a ask) options(streamed bool) []llms.CallOption {
	opts := []llms.CallOption{llms.WithN(1)}
	switch {
	case a.off:
		opts = append(opts, llms.WithReasoningDisabled())
	case a.adaptive:
		opts = append(opts, llms.WithAdaptiveReasoning(a.effort))
	case a.effort != "" || a.budget > 0:
		opts = append(opts, llms.WithReasoning(a.effort, a.budget))
	}
	if a.maxTokens > 0 {
		opts = append(opts, llms.WithMaxTokens(a.maxTokens))
	}
	if a.temperature > 0 {
		opts = append(opts, llms.WithTemperature(a.temperature))
	}
	if a.topP > 0 {
		opts = append(opts, llms.WithTopP(a.topP))
	}
	if a.stop != nil {
		opts = append(opts, llms.WithStopWords(a.stop))
	}
	if a.tools {
		opts = append(opts, llms.WithTools(lookupTool()))
	}
	switch a.force {
	case "any":
		opts = append(opts, llms.WithToolChoice("required"))
	case "named":
		opts = append(opts, llms.WithToolChoice(llms.ToolChoice{
			Type: "function", Function: &llms.FunctionReference{Name: toolName},
		}))
	}
	if a.schema {
		opts = append(opts, llms.WithStructuredOutput(schemaConfig()))
	} else if a.json {
		opts = append(opts, llms.WithJSONMode())
	}
	if streamed {
		opts = append(opts, llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))
	}
	return opts
}

func (s *subject) wire(turn string) *wire {
	c := s.any()
	w := &wire{turn: turn, shape: c.replay}
	if c.card != nil {
		w.models = reply{http.StatusOK, jsonText(object{
			"id": s.model, "object": "model", "capabilities": object{"completion_chat": true, "reasoning": true},
			"reasoning_efforts": c.card,
		})}.serve
	}
	if s.door == "ollama" {
		w.show = showOf(c.effort)
	}
	return w
}

func showOf(rule effortRule) string {
	switch {
	case len(rule.accepted) == 0:
		return "null"
	case slices.Equal(rule.accepted, []string{"true"}):
		return `{"values":[true,false],"default":true}`
	}
	return fmt.Sprintf(`{"values":["%s"],"default":"%s"}`,
		strings.Join(rule.accepted, `","`), rule.accepted[len(rule.accepted)-1])
}

func (s *subject) call(a ask, streamed bool) (outcome, error) {
	question := llms.TextParts(llms.ChatMessageTypeHuman, "Answer in JSON: what is the weather in the city?")
	messages := []llms.MessageContent{question}
	if a.history {
		earlier, err := s.toolTurn(a, streamed)
		if err != nil {
			return outcome{}, err
		}
		messages = append(messages, earlier...)
	}
	w := s.wire("")
	model, err := openDoor(s.door, s.host, s.model, w)
	if err != nil {
		return outcome{}, err
	}
	response, err := model.GenerateContent(context.Background(), messages, a.options(streamed)...)
	o := outcome{streamed: streamed, sent: w.requests(), lookups: w.lookedUp(), err: err}
	if response != nil {
		o.warnings = response.Warnings
	}
	return o, nil
}

func (s *subject) toolTurn(a ask, streamed bool) ([]llms.MessageContent, error) {
	first, err := openDoor(s.door, s.host, s.model, s.wire("tool-call"))
	if err != nil {
		return nil, err
	}
	a.history = false
	response, err := first.GenerateContent(context.Background(), []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "What is the weather in the city?"),
	}, a.options(streamed)...)
	if err != nil {
		return nil, fmt.Errorf("the first turn: %w", err)
	}
	turn := llms.MessageContent{Role: llms.ChatMessageTypeAI}
	callID := ""
	for _, choice := range response.Choices {
		turn.Parts = append(turn.Parts, choice.Message().Parts...)
		for _, call := range choice.ToolCalls {
			callID = call.ID
		}
	}
	return []llms.MessageContent{turn, {
		Role:  llms.ChatMessageTypeTool,
		Parts: []llms.ContentPart{llms.ToolCallResponse{ToolCallID: callID, Name: toolName, Content: toolResult}},
	}}, nil
}

func (s *subject) speaksClaude() bool {
	return strings.Contains(s.model, "claude") && (s.door == "anthropic" || s.door == "bedrock")
}

func (s *subject) ceiling() int {
	for _, c := range s.apis {
		if c.limit.unstreamed > 0 {
			return c.limit.unstreamed
		}
	}
	return 0
}

func (s *subject) depth() ask {
	for _, c := range s.apis {
		switch {
		case slices.Contains(c.effort.accepted, "high"):
			return ask{effort: llms.ReasoningHigh}
		case c.effort.kind != "levels" && c.budget.kind == "span":
			return ask{budget: 4096, maxTokens: 16000}
		}
	}
	return ask{effort: llms.ReasoningHigh}
}

func (s *subject) asks() []ask {
	asks := []ask{
		{}, {off: true}, {budget: 4096, maxTokens: 16000}, {maxTokens: 5000},
		{effort: llms.ReasoningHigh, budget: 4096, maxTokens: 16000},
		{budget: 500, maxTokens: 16000},
	}
	for _, effort := range efforts() {
		asks = append(asks, ask{effort: effort})
		if s.speaksClaude() {
			asks = append(asks, ask{effort: effort, adaptive: true})
		}
	}
	if ceiling := s.ceiling(); ceiling > 0 {
		asks = append(asks, ask{maxTokens: ceiling + 7000})
	}
	thinking := []ask{{}, {off: true}, {effort: llms.ReasoningHigh}, {budget: 4096, maxTokens: 16000}}
	if s.speaksClaude() {
		thinking = append(thinking, ask{effort: llms.ReasoningHigh, adaptive: true})
	}
	for _, base := range thinking {
		for _, change := range []func(*ask){
			func(a *ask) { a.temperature = 0.3 },
			func(a *ask) { a.temperature = 1.4 },
			func(a *ask) { a.temperature = 2 },
			func(a *ask) { a.topP = 0.5 },
			func(a *ask) { a.topP = 0.97 },
			func(a *ask) { a.temperature, a.topP = 0.3, 0.97 },
			func(a *ask) { a.stop = []string{"END"} },
			func(a *ask) { a.stop = []string{"END", "STOP"} },
			func(a *ask) { a.tools = true },
			func(a *ask) { a.tools, a.force = true, "any" },
			func(a *ask) { a.tools, a.force = true, "named" },
			func(a *ask) { a.json = true },
			func(a *ask) { a.schema = true },
		} {
			a := base
			change(&a)
			asks = append(asks, a)
		}
	}
	return asks
}

type report struct {
	s     *subject
	order []problem
	modes map[problem][]string
	rows  map[problem]*contract
	body  map[problem]string
}

func (r *report) add(c *contract, o outcome, problems []problem) {
	mode := "plain"
	if o.streamed {
		mode = "streamed"
	}
	for _, p := range problems {
		if _, ok := r.modes[p]; !ok {
			r.order = append(r.order, p)
			r.rows[p] = c
			if len(o.sent) > 0 {
				r.body[p] = o.sent[len(o.sent)-1].raw
			}
		}
		if !slices.Contains(r.modes[p], mode) {
			r.modes[p] = append(r.modes[p], mode)
		}
	}
}

func (r *report) fail(t *testing.T) {
	t.Helper()

	for _, p := range r.order {
		c, body := r.rows[p], r.body[p]
		if len(body) > 900 {
			body = body[:900] + "..."
		}
		t.Errorf("door=%s host=%s model=%s api=%s calls=%s\n\toption: %s\n\twant:   %s\n\tgot:    %s\n\tsource: %s\n\tbody:   %s",
			r.s.door, r.s.host, r.s.model, c.api, strings.Join(r.modes[p], "+"), p.option, p.want, p.got, c.source, body)
	}
}

func TestEveryModelLeavesAsItsVendorDocuments(t *testing.T) {
	t.Parallel()

	for _, s := range subjectsOf(loadContracts(t)) {
		t.Run(s.name(), func(t *testing.T) {
			t.Parallel()

			r := &report{
				s: s, modes: make(map[problem][]string), rows: make(map[problem]*contract), body: make(map[problem]string),
			}
			for _, a := range s.asks() {
				for _, streamed := range []bool{false, true} {
					o, err := s.call(a, streamed)
					require.NoError(t, err, a.String())
					c, problems := judge(s, a, o)
					r.add(c, o, problems)
				}
			}
			r.history(t)
			r.fail(t)
		})
	}
}

func (r *report) history(t *testing.T) {
	t.Helper()

	for _, base := range []ask{{}, r.s.depth()} {
		for _, streamed := range []bool{false, true} {
			a := base
			a.tools, a.history = true, true
			o, err := r.s.call(a, streamed)
			if err != nil {
				t.Errorf("%s: %s: %v", r.s.name(), a, err)
				continue
			}
			c, problems := judge(r.s, a, o)
			if len(o.sent) > 0 {
				f := findings{items: problems}
				sent := o.sent[len(o.sent)-1]
				if rule := r.s.apis[sent.api]; rule != nil {
					checkReplay(&f, rule, sent)
				}
				checkToolTurn(&f, sent)
				problems = f.items
			}
			r.add(c, o, problems)
		}
	}
}
