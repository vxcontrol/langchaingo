package openai

import (
	"math"
	"strconv"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/openai/internal/openaiclient"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

type warnCtx struct {
	model string
	sink  *llms.Warnings
}

type samplingLimit struct {
	maxTemperature, minTopP   float64
	temperatureRule, topPRule string
}

const aboveZero = math.SmallestNonzeroFloat64

var samplingLimits = map[reasoning.Vendor]samplingLimit{
	reasoning.VendorZAI: {
		1, 0.01,
		"Z.ai takes a temperature from 0 to 1", "Z.ai takes a top_p from 0.01 to 1",
	},
	reasoning.VendorMistral: {
		1.5, aboveZero,
		"Mistral takes a temperature from 0 to 1.5", "Mistral takes a top_p above 0 and up to 1",
	},
	reasoning.VendorDashScope: {
		1.99, aboveZero,
		"Alibaba Cloud takes a temperature from 0 and below 2", "Alibaba Cloud takes a top_p above 0 and up to 1",
	},
	reasoning.VendorDeepSeek: {
		2, aboveZero,
		"DeepSeek takes a temperature from 0 to 2", "DeepSeek takes a top_p above 0 and up to 1",
	},
	reasoning.VendorXAI: {
		2, aboveZero,
		"xAI takes a temperature from 0 to 2", "xAI takes a top_p above 0 and up to 1",
	},
}

var openAIChatSampling = samplingLimit{
	2, aboveZero,
	"OpenAI takes a temperature from 0 to 2", "Chat Completions takes a top_p above 0 and up to 1 for this model",
}

var deepSeekOnMiniMaxSampling = samplingLimit{
	2, 0.95,
	"MiniMax takes a temperature from 0 to 2 for this model", "MiniMax takes a top_p from 0.95 to 1 for this model",
}

func (o *LLM) samplingLimitOf(model string, opts llms.CallOptions, thinks func() bool) (samplingLimit, bool) {
	if reasoning.FixesSampling(model, o.host) {
		return samplingLimit{}, false
	}
	if reasoning.DeepSeekOnMiniMax(model, o.host) {
		return deepSeekOnMiniMaxSampling, thinks()
	}
	if onResponses := o.takesResponses(model, opts); o.servedByOpenAI() && (onResponses || reasoning.IsReasoningModel(model)) {
		limit := openAIChatSampling
		if onResponses {
			limit.minTopP, limit.topPRule = 0, "OpenAI takes a top_p from 0 to 1"
		}
		return limit, !refusesSamplingWhileThinking(model, thinks)
	}
	vendor := reasoning.ServedBy(model, o.host)
	if vendor == reasoning.VendorUnknown && o.reachesMistral(model) && reasoning.ServedByMistral(model) {
		vendor = reasoning.VendorMistral
	}
	limit, ok := samplingLimits[vendor]
	return limit, ok
}

type samplingSnapshot struct {
	temperature      *float64
	topP             *float64
	topK             *int
	minP             *float64
	frequencyPenalty *float64
	presencePenalty  *float64
	logProbs         bool
	topLogProbs      int
}

func takeSamplingSnapshot(req *openaiclient.ChatRequest, opts llms.CallOptions) samplingSnapshot {
	return samplingSnapshot{
		temperature:      req.Temperature,
		topP:             req.TopP,
		topK:             req.TopK,
		minP:             req.MinP,
		frequencyPenalty: req.FrequencyPenalty,
		presencePenalty:  req.PresencePenalty,
		logProbs:         req.LogProbs && opts.LogProbs != nil && *opts.LogProbs,
		topLogProbs:      req.TopLogProbs,
	}
}

func (s samplingSnapshot) report(
	req *openaiclient.ChatRequest, model, reason string, runsAtTemperature, runsAtTopP float64, warn *llms.Warnings,
) {
	warn.AddSamplingChange("WithTemperature", model, reason, s.temperature, req.Temperature, runsAtTemperature)
	warn.AddSamplingChange("WithTopP", model, reason, s.topP, req.TopP, runsAtTopP)
	addTopKChange(warn, model, reason, s.topK, req.TopK)
	addNonZeroChange(warn, "WithMinP", model, "the model rejects min_p", s.minP, req.MinP)
	addNonZeroChange(warn, "WithFrequencyPenalty", model, reason, s.frequencyPenalty, req.FrequencyPenalty)
	addNonZeroChange(warn, "WithPresencePenalty", model, reason, s.presencePenalty, req.PresencePenalty)

	if s.logProbs && !req.LogProbs {
		warn.Add(llms.Warning{
			Kind: llms.WarningDrop, Option: "WithLogProbs", Model: model,
			Asked: "true", Reason: reason,
		})
	}
	if s.topLogProbs > 0 && req.TopLogProbs != s.topLogProbs {
		warn.Add(llms.Warning{
			Kind: llms.WarningDrop, Option: "WithTopLogProbs", Model: model,
			Asked: strconv.Itoa(s.topLogProbs), Reason: reason,
		})
	}
}

const refusedByEndpoint = "the endpoint refuses the whole request when this field is present"

func addNonZeroChange(warn *llms.Warnings, option, model, reason string, before, after *float64) {
	if before == nil || *before == 0 {
		return
	}
	warn.AddFloatChange(option, model, reason, before, after)
}

func addTopKChange(warn *llms.Warnings, model, reason string, before, after *int) {
	if before == nil || *before == 0 {
		return
	}
	warn.AddIntChange("WithTopK", model, reason, before, after)
}

func reportOpenAIUnread(warn *llms.Warnings, model string, opts llms.CallOptions) {
	const unread = "the door builds no field for it"

	warn.AddUnreadOptions(model, opts, unread,
		"WithMinP", "WithRepetitionPenalty", "WithFrequencyPenalty", "WithPresencePenalty",
		"WithTopK", "WithN", "WithTopLogProbs", "WithSeed", "WithVerbosity",
		"WithLogProbs", "WithJSONMode", "WithFunctions", "WithMetadata", "WithWebSearch")
}

func samplingReason(model, host string, thinks func() bool) string {
	switch {
	case reasoning.ClaudeRejectsSampling(model):
		return "the model rejects sampling parameters"
	case reasoning.GeminiIgnoresSampling(model):
		return "the model ignores sampling parameters"
	case reasoning.FixesSampling(model, host):
		return "the model runs on fixed sampling"
	case refusesSamplingWhileThinking(model, thinks):
		return "the model refuses sampling while thinking"
	case reasoning.SamplesAsDeepSeek(model, host) && thinks() && !reasoning.DeepSeekTakesTopPWhileThinking(model):
		return "the model ignores temperature and top_p while thinking"
	case reasoning.SamplesAsDeepSeek(model, host) && thinks():
		return "the model ignores temperature while thinking"
	case reasoning.SamplesAsDeepSeek(model, host):
		return "the model ignores top_p when not thinking"
	default:
		return "the model does not accept this combination of sampling parameters"
	}
}

func reportOpenAIReasoning(
	warn *llms.Warnings, model string, cfg *llms.ReasoningConfig, req *openaiclient.ChatRequest, reported bool,
) {
	if cfg == nil {
		return
	}
	effort, budget := "", 0
	if req.ReasoningEffort != nil {
		effort = string(*req.ReasoningEffort)
	}
	if req.ThinkingBudget != nil {
		budget = *req.ThinkingBudget
	}
	if req.Thinking != nil && req.Thinking.BudgetTokens > 0 {
		budget = req.Thinking.BudgetTokens
	}
	if req.Reasoning != nil {
		if req.Reasoning.Effort != "" {
			effort = string(req.Reasoning.Effort)
		}
		if req.Reasoning.MaxTokens > 0 {
			budget = req.Reasoning.MaxTokens
		}
	}
	reportOpenAIEffort(warn, model, cfg, effort, reported)
	warn.AddBudget(model, cfg, budget, effort)
}

func reportOpenAIEffort(warn *llms.Warnings, model string, cfg *llms.ReasoningConfig, sent string, reported bool) {
	asked := string(cfg.Effort)
	dropped, clamped := "the door sends no effort field on this model",
		"the door sends only the efforts it records this model as accepting"
	if reported {
		dropped, clamped = "the API reports no effort values for the model",
			"the door sends only the efforts the API reports the model as accepting"
	}
	switch {
	case asked == "" || asked == string(llms.ReasoningNone):
		return
	case sent == "" || sent == reasoning.OpenAIDisableEffort:
		warn.Add(llms.Warning{
			Kind: llms.WarningDrop, Option: "WithReasoning", Model: model,
			Asked: asked, Reason: dropped,
		})
	case asked != sent:
		warn.Add(llms.Warning{
			Kind: llms.WarningClamp, Option: "WithReasoning", Model: model,
			Asked: asked, Sent: sent, Reason: clamped,
		})
	}
}

func reportDelegatedDepth(warn *llms.Warnings, model string, delegated bool, sent string) {
	if !delegated {
		return
	}
	kind := llms.WarningDrop
	if sent != "" {
		kind = llms.WarningSubstitute
	}
	warn.Add(llms.Warning{
		Kind: kind, Option: "WithAdaptiveReasoning", Model: model,
		Asked: "adaptive", Sent: sent,
		Reason: "this model does not reason unless an effort asks it to, and none was named",
	})
}

func reportAdaptiveRefused(warn *llms.Warnings, model string) {
	warn.Add(llms.Warning{
		Kind: llms.WarningDrop, Option: "WithAdaptiveReasoning", Model: model,
		Asked:  "adaptive",
		Reason: "the endpoint refuses adaptive thinking",
	})
}
