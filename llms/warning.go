package llms

import (
	"cmp"
	"errors"
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

// WarningKind names what a door did to a caller option on the way to the wire.
type WarningKind string

const (
	WarningDrop       WarningKind = "drop"
	WarningClamp      WarningKind = "clamp"
	WarningSubstitute WarningKind = "substitute"
	// WarningInherit marks a model the tables do not list: the door applied the
	// rules of the documented release it follows, or sent a request that release
	// refuses.
	WarningInherit WarningKind = "inherit"
)

// Warning reports one caller option that did not reach the vendor as asked, or
// the token usage a cut stream did not deliver to the caller.
// Asked and Sent are rendered values; an empty Sent means nothing reached the wire.
type Warning struct {
	Kind   WarningKind
	Option string
	Model  string
	Asked  string
	Sent   string
	Reason string
}

func renderFloat(v *float64) string {
	if v == nil {
		return ""
	}
	return strconv.FormatFloat(*v, 'g', -1, 64)
}

func renderInt(v *int) string {
	if v == nil {
		return ""
	}
	return strconv.Itoa(*v)
}

func (w Warning) String() string {
	sent := w.Sent
	if sent == "" {
		sent = "nothing"
	}
	return fmt.Sprintf("%s: %s asked %s, %s sent %s on %s (%s)",
		w.Kind, w.Option, w.Asked, w.Option, sent, w.Model, w.Reason)
}

// Warnings collects Warning values while a request is built. A nil *Warnings is
// valid and keeps nothing.
type Warnings struct {
	items []Warning
}

func (w *Warnings) Add(warning Warning) {
	if w == nil {
		return
	}
	w.items = append(w.items, warning)
}

// AddFloatChange records an optional float option that the door changed on the
// way to the wire. A nil after means the option never reached it.
func (w *Warnings) AddFloatChange(option, model, reason string, before, after *float64) {
	w.addChange(option, model, reason, renderFloat(before), renderFloat(after))
}

// AddSamplingChange is AddFloatChange for a field without which the model samples at
// runsAt: a caller who asked for that very value loses nothing.
func (w *Warnings) AddSamplingChange(option, model, reason string, before, after *float64, runsAt float64) {
	if before != nil && after == nil && *before == runsAt {
		return
	}
	w.AddFloatChange(option, model, reason, before, after)
}

func (w *Warnings) AddIntChange(option, model, reason string, before, after *int) {
	w.addChange(option, model, reason, renderInt(before), renderInt(after))
}

func (w *Warnings) addChange(option, model, reason, before, after string) {
	switch {
	case before == "" || before == after:
		return
	case after == "":
		w.Add(Warning{
			Kind: WarningDrop, Option: option, Model: model,
			Asked: before, Reason: reason,
		})
	default:
		w.Add(Warning{
			Kind: WarningSubstitute, Option: option, Model: model,
			Asked: before, Sent: after, Reason: reason,
		})
	}
}

var unreadCatalogue = []struct {
	option string
	asked  func(CallOptions) string
}{
	{"WithMinP", func(o CallOptions) string { return askedFloat(o.MinP) }},
	{"WithRepetitionPenalty", func(o CallOptions) string { return askedFloat(o.RepetitionPenalty) }},
	{"WithFrequencyPenalty", func(o CallOptions) string { return askedFloat(o.FrequencyPenalty) }},
	{"WithPresencePenalty", func(o CallOptions) string { return askedFloat(o.PresencePenalty) }},
	{"WithTopK", func(o CallOptions) string { return askedInt(o.TopK, 0) }},
	{"WithN", func(o CallOptions) string { return askedInt(o.N, 1) }},
	{"WithCandidateCount", func(o CallOptions) string { return askedInt(o.CandidateCount, 1) }},
	{"WithTopLogProbs", func(o CallOptions) string { return askedInt(o.TopLogProbs, 0) }},
	{"WithMinLength", func(o CallOptions) string { return askedInt(o.MinLength, 0) }},
	{"WithMaxLength", func(o CallOptions) string { return askedInt(o.MaxLength, 0) }},
	{"WithSeed", func(o CallOptions) string {
		if o.Seed == nil {
			return ""
		}
		return strconv.Itoa(*o.Seed)
	}},
	{"WithVerbosity", func(o CallOptions) string { return askedString(o.Verbosity) }},
	{"WithResponseMIMEType", func(o CallOptions) string { return askedString(o.ResponseMIMEType) }},
	{"WithInferenceSpeed", func(o CallOptions) string { return askedString(o.InferenceSpeed) }},
	{"WithLogProbs", func(o CallOptions) string {
		if o.LogProbs != nil && *o.LogProbs {
			return "true"
		}
		return ""
	}},
	{"WithJSONMode", func(o CallOptions) string {
		if o.JSONMode && o.StructuredOutput == nil {
			return "true"
		}
		return ""
	}},
	{"WithFunctions", func(o CallOptions) string {
		if len(o.Functions) == 0 {
			return ""
		}
		return strconv.Itoa(len(o.Functions)) + " functions"
	}},
	{"WithWebSearch", func(o CallOptions) string {
		if o.WebSearchOptions == nil {
			return ""
		}
		return "web search"
	}},
	{"WithMetadata", callersMetadata},
}

// callersMetadata leaves out the keys with a colon, where the doors keep options of their own.
func callersMetadata(o CallOptions) string {
	var keys []string
	for key := range o.Metadata {
		if !strings.Contains(key, ":") {
			keys = append(keys, key)
		}
	}
	sort.Strings(keys)
	return strings.Join(keys, ", ")
}

func askedFloat(v *float64) string {
	if v == nil || *v == 0 {
		return ""
	}
	return strconv.FormatFloat(*v, 'g', -1, 64)
}

func askedInt(v *int, neutral int) string {
	if v == nil || *v == neutral {
		return ""
	}
	return strconv.Itoa(*v)
}

func askedString(v *string) string {
	if v == nil {
		return ""
	}
	return *v
}

// AddUnreadOptions reports every catalogue option the caller set that this door
// leaves off the wire. carried names the ones it does put there.
func (w *Warnings) AddUnreadOptions(model string, opts CallOptions, reason string, carried ...string) {
	onTheWire := make(map[string]bool, len(carried))
	for _, option := range carried {
		onTheWire[option] = true
	}
	for _, entry := range unreadCatalogue {
		if onTheWire[entry.option] {
			continue
		}
		if asked := entry.asked(opts); asked != "" {
			w.Add(Warning{
				Kind: WarningDrop, Option: entry.option, Model: model,
				Asked: asked, Reason: reason,
			})
		}
	}
}

// AddUsageLost reports token counts that never arrived, so their zeros are no free call.
func (w *Warnings) AddUsageLost(model, reason string) {
	w.Add(Warning{Kind: WarningDrop, Option: "usage", Model: model, Asked: "token counts", Reason: reason})
}

// AddUnreadExtraBody records the WithExtraBody fields a door cannot merge.
func (w *Warnings) AddUnreadExtraBody(model string, opts CallOptions, reason string) {
	extraBody := ExtraBody(opts)
	if len(extraBody) == 0 {
		return
	}
	keys := make([]string, 0, len(extraBody))
	for key := range extraBody {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	w.Add(Warning{
		Kind: WarningDrop, Option: "WithExtraBody", Model: model,
		Asked: strings.Join(keys, ", "), Reason: reason,
	})
}

// AddInherited records that the tables answer for model with the rules of the
// documented release it follows.
func (w *Warnings) AddInherited(model string) {
	documented, inherited := reasoning.InheritedModel(model)
	if !inherited {
		return
	}
	w.Add(Warning{
		Kind: WarningInherit, Option: "WithModel", Model: model, Asked: model, Sent: model,
		Reason: "the tables do not list this version, so the door applies the rules of " + documented,
	})
}

// AddInheritedReported is AddInherited for a model the door also asked the
// vendor's model API about and applied the answer before the inherited rules.
func (w *Warnings) AddInheritedReported(model string) {
	documented, inherited := reasoning.InheritedModel(model)
	if !inherited {
		return
	}
	w.Add(Warning{
		Kind: WarningInherit, Option: "WithModel", Model: model, Asked: model, Sent: model,
		Reason: "the tables do not list this version, so the door applies what the API reports about the model " +
			"and the rules of " + documented + " for the rest",
	})
}

// KeepRefusal reports whether a door refuses before the network. It does for a
// model the tables list; a model that only inherits the refusal goes out, and the
// refusal is recorded against option with sent, what the door puts on the wire
// instead ("" when nothing).
func (w *Warnings) KeepRefusal(model, option, asked, sent string, refusal error) bool {
	documented, inherited := reasoning.InheritedModel(model)
	if !inherited {
		return true
	}
	w.Add(Warning{
		Kind: WarningInherit, Option: option, Model: model, Asked: asked, Sent: sent,
		Reason: fmt.Sprintf("%s refuses this (%v), but the tables do not list this version", documented, refusal),
	})
	return false
}

// KeepOffRefusal is KeepRefusal for WithReasoningDisabled on a model whose thinking
// cannot be switched off; off is the disable the door sends when the model only
// inherits the refusal.
func (w *Warnings) KeepOffRefusal(model string, off reasoning.OffWire) bool {
	return w.KeepRefusal(model, "WithReasoningDisabled", "off", offSent(off),
		&reasoning.ErrReasoningOffUnsupported{Model: model})
}

func offSent(off reasoning.OffWire) string {
	switch off { //nolint:exhaustive // every other wire is a plain disable
	case reasoning.OffOmit, reasoning.OffUnsupported:
		return ""
	case reasoning.OffMinimalLevel:
		return "minimal"
	case reasoning.OffBetweenToolsClaude:
		return "between_tools"
	}
	return "off"
}

func (w *Warnings) AddToolChoiceWithoutTools(model string, choice any) {
	name, forced := ForcedToolName(choice)
	if !forced {
		return
	}
	w.Add(Warning{
		Kind: WarningDrop, Option: "WithToolChoice", Model: model,
		Asked: cmp.Or(name, ToolChoiceAny.String()), Reason: "the request carries no tools to choose from",
	})
}

func (w *Warnings) ToolsWithAFunction(model string, tools []Tool) ([]Tool, error) {
	sent := make([]Tool, 0, len(tools))
	for i, tool := range tools {
		switch {
		case tool.Function != nil:
			sent = append(sent, tool)
		case tool.Type != "" && tool.Type != "function":
			return nil, NewError(ErrCodeInvalidRequest, "",
				fmt.Sprintf("tool %d has type %q and no function, and this door sends only function tools", i, tool.Type))
		}
	}
	if dropped := len(tools) - len(sent); dropped > 0 {
		w.Add(Warning{
			Kind: WarningDrop, Option: "WithTools", Model: model,
			Asked:  strconv.Itoa(dropped) + " tools",
			Reason: "a tool without a function definition has nothing to send",
		})
		return sent, nil
	}
	return tools, nil
}

// AddBudget records a thinking budget that did not go out as asked: sentTokens is
// the budget on the wire, sentEffort the effort beside it or in its place.
func (w *Warnings) AddBudget(model string, cfg *ReasoningConfig, sentTokens int, sentEffort string) {
	if !cfg.HasExplicitTokens() || cfg.Tokens == sentTokens {
		return
	}
	warning := Warning{
		Kind: WarningDrop, Option: "WithReasoning", Model: model,
		Asked:  strconv.Itoa(cfg.Tokens) + " tokens",
		Reason: "the door sends no thinking budget on this model",
	}
	switch {
	case sentTokens > 0:
		warning.Kind, warning.Sent = WarningClamp, strconv.Itoa(sentTokens)+" tokens"
		warning.Reason = "the thinking budget is capped by the answer limit and by what the model records"
	case sentEffort != "" && (cfg.Effort == "" || cfg.Effort == ReasoningNone):
		warning.Kind, warning.Sent = WarningSubstitute, sentEffort
		warning.Reason = "the door turns the thinking budget into the effort this model takes"
	}
	w.Add(warning)
}

func (w *Warnings) AddOffFloor(model, floor string) {
	w.Add(Warning{
		Kind: WarningSubstitute, Option: "WithReasoningDisabled", Model: model,
		Asked: "off", Sent: floor,
		Reason: "this model has no off switch, only a lowest thinking level",
	})
}

// ClampClaudeTemperature takes the temperature the thinking rules left in place:
// a value they replaced is theirs to report, not a clamp.
func (w *Warnings) ClampClaudeTemperature(model string, temperature *float64) *float64 {
	if temperature == nil {
		return nil
	}
	clamped := reasoning.ClaudeClampTemperature(model, *temperature)
	if clamped == *temperature {
		return temperature
	}
	w.Add(Warning{
		Kind: WarningClamp, Option: "WithTemperature", Model: model,
		Asked: renderFloat(temperature), Sent: renderFloat(&clamped),
		Reason: "Claude takes a temperature from 0 to 1",
	})
	return &clamped
}

type refusedRequest struct {
	error
	warnings []Warning
}

func (e *refusedRequest) Unwrap() error { return e.error }

// Explain attaches the warnings to the error of a call that returned no answer to
// carry them; WarningsOf reads them back.
func (w *Warnings) Explain(err error) error {
	if err == nil || len(w.List()) == 0 {
		return err
	}
	return &refusedRequest{err, w.List()}
}

// WarningsOf returns what a door changed in the request that err answers. It is
// empty when the call returned an answer: ContentResponse.Warnings holds them then.
func WarningsOf(err error) []Warning {
	var refused *refusedRequest
	if errors.As(err, &refused) {
		return refused.warnings
	}
	return nil
}

func (w *Warnings) List() []Warning {
	if w == nil {
		return nil
	}
	return w.items
}
