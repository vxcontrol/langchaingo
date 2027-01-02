package openai

import (
	"context"
	"errors"
	"net/http"
	"regexp"
	"slices"
	"strings"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/openai/internal/openaiclient"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

// serverRefusal is what a server answered 400 to for a model: a field of the request, or a combination.
type serverRefusal struct{ model, what string }

const (
	thinkingBesideTools = "thinking beside tools"
	thinkingField       = "thinking"
	enableThinkingField = "enable_thinking"
	effortField         = "reasoning_effort"
	templateField       = "chat_template_kwargs"
)

// unknownField reads how servers say that they do not take a field: the words alone stand in
// refusals of other kinds too.
var unknownField = regexp.MustCompile(`(?i)(?:not support parameters: \[[^\]]*|arguments? supplied: |` +
	`unknown (?:parameter|field|name):? |unsupported parameter: |property |not permitted, field: |not allowed \(|extraneous key \[|` +
	`['"]loc['"]: ?[(\[]['"]body['"], ?)['"\x60]?(thinking|reasoning)\b`)

func (o *LLM) refuses(model, what string) bool {
	if o.met[what] {
		return true
	}
	_, refused := o.refusals.Load(serverRefusal{model, what})
	return refused
}

// askUntilTaken asks again without what the server refuses the request for. The other calls of the
// client learn of it when the request passes without it: another fault is answered 400 with the
// same words again.
func (o *LLM) askUntilTaken(
	ctx context.Context, messages []llms.MessageContent, opts *llms.CallOptions,
) (*openaiclient.ChatRequest, *openaiclient.ChatCompletionResponse, *llms.Warnings, error) {
	asked, call := *opts, *o
	call.met = map[string]bool{}
	req, result, warn, err := call.ask(ctx, messages, opts)
	for result == nil {
		met := len(call.met)
		for _, what := range call.refusedIn(err, req, *opts) {
			call.met[what] = true
		}
		if len(call.met) == met {
			break
		}
		*opts = asked
		req, result, warn, err = call.ask(ctx, messages, opts)
	}
	if result != nil {
		for what := range call.met {
			o.refusals.Store(serverRefusal{o.effectiveModel(*opts), what}, true)
		}
	}
	return req, result, warn, err
}

func (o *LLM) refusedIn(err error, req *openaiclient.ChatRequest, opts llms.CallOptions) []string {
	var answer *llms.APIError
	if req == nil || !errors.As(err, &answer) ||
		answer.StatusCode != http.StatusBadRequest && answer.StatusCode != http.StatusUnprocessableEntity {
		return nil
	}
	model := o.effectiveModel(opts)
	if o.refusesThinkingBesideTools(req, model, answer.Message) && !extraBodySetsEffort(opts) {
		return []string{thinkingBesideTools}
	}
	isOff := opts.Reasoning.ResolveMode() == llms.ReasoningOff
	if isOff && !reasoning.OffIsBestEffort(model, o.host) {
		return nil
	}
	var told []string
	for _, of := range []struct {
		field  string
		isSent bool
	}{
		{templateField, req.ChatTemplateKwargs != nil},
		{thinkingField, req.Thinking != nil},
		{effortField, req.ReasoningEffort != nil || req.Reasoning != nil},
		{enableThinkingField, req.EnableThinking != nil},
	} {
		isArgument := of.field == enableThinkingField && slices.Contains(told, templateField)
		isOptional := isOff || of.field == templateField
		if of.isSent && isOptional && !isArgument && llms.ExtraBody(opts)[of.field] == nil && refusesField(answer.Message, of.field) {
			told = append(told, of.field)
		}
	}
	return told
}

func (o *LLM) refusesThinkingBesideTools(req *openaiclient.ChatRequest, model, message string) bool {
	if req.ReasoningEffort != nil || req.Reasoning != nil || o.refuses(model, effortField) ||
		!strings.Contains(message, "Function tools with reasoning_effort are not supported") {
		return false
	}
	caps := reasoning.OpenAIReasoningCapsFor(reasoning.RouteOn(model, o.host))
	return !reasoning.ChatToolsUnsupported(model) && (!caps.Known || caps.CanDisable)
}

func refusesField(message, field string) bool {
	word := field
	switch field {
	case effortField:
		if strings.Contains(message, field) || strings.Contains(message, "reasoning.effort") || strings.Contains(message, "think value") {
			return true
		}
		word = "reasoning"
	case thinkingField:
	default:
		return strings.Contains(message, field)
	}
	return slices.ContainsFunc(unknownField.FindAllStringSubmatch(message, -1), func(told []string) bool { return told[1] == word })
}
