package googleai

import (
	"strconv"
	"strings"

	"google.golang.org/genai"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

func reportGoogleAIOptions(warn *llms.Warnings, model string, opts llms.CallOptions, tc *genai.ThinkingConfig) {
	warn.AddUnreadExtraBody(model, opts, extraBodyUnread)

	if opts.N != nil && *opts.N != 1 {
		warn.Add(llms.Warning{
			Kind: llms.WarningDrop, Option: "WithN", Model: model,
			Asked:  strconv.Itoa(*opts.N),
			Reason: "the door sends candidate_count and never reads n",
		})
	}
	warn.AddUnreadOptions(model, opts, "the door's generation config has no field to set",
		"WithTopK", "WithCandidateCount", "WithSeed", "WithN",
		"WithFrequencyPenalty", "WithPresencePenalty", "WithResponseMIMEType", "WithJSONMode")
	reportGoogleAIThinking(warn, model, opts, tc)
}

func askedDepth(cfg *llms.ReasoningConfig, maxTokens int, asTokens bool) string {
	if asTokens {
		return strconv.Itoa(cfg.Tokens) + " tokens"
	}
	return string(cfg.GetEffort(maxTokens))
}

func reportGoogleAIThinking(warn *llms.Warnings, model string, opts llms.CallOptions, tc *genai.ThinkingConfig) {
	cfg := opts.Reasoning
	if cfg == nil {
		return
	}
	if cfg.ResolveMode() == llms.ReasoningOff {
		reportGoogleAIDisableFloor(warn, model, tc)
		return
	}
	if cfg.ResolveMode() != llms.ReasoningOn {
		return
	}
	if tc == nil {
		asked := askedDepth(cfg, opts.GetMaxTokens(), cfg.HasExplicitTokens())
		warn.Add(llms.Warning{
			Kind: llms.WarningDrop, Option: "WithReasoning", Model: model,
			Asked: asked, Reason: "this model does not think, so the door sends no thinking config",
		})
		return
	}
	if !reasoning.GeminiSupportsThinking(model) {
		if cfg.Effort != "" || cfg.HasExplicitTokens() {
			warn.Add(llms.Warning{
				Kind: llms.WarningDrop, Option: "WithReasoning", Model: model,
				Asked:  askedDepth(cfg, opts.GetMaxTokens(), cfg.HasExplicitTokens()),
				Reason: "the API reports that the model thinks, but the door knows no thinking level or budget for it",
			})
		}
		return
	}

	if reasoning.GeminiTogglesThinkingByLevel(model) {
		sent := string(genai.ThinkingLevelHigh)
		asked := askedDepth(cfg, opts.GetMaxTokens(), cfg.HasExplicitTokens())
		if !strings.EqualFold(asked, sent) {
			warn.Add(llms.Warning{
				Kind: llms.WarningSubstitute, Option: "WithReasoning", Model: model,
				Asked: asked, Sent: sent,
				Reason: "the door drives this family by thinking level and sends its top level whatever was asked",
			})
		}
		return
	}

	noBudget := reasoning.GeminiTakesNoThinkingBudget(model) && cfg.HasExplicitTokens()
	if levels := reasoning.GeminiThinkingLevels(model); levels != nil && len(levels) == 0 && (noBudget || !cfg.HasExplicitTokens()) {
		asked := askedDepth(cfg, opts.GetMaxTokens(), noBudget)
		if cfg.Effort != "" || noBudget {
			warn.Add(llms.Warning{
				Kind: llms.WarningDrop, Option: "WithReasoning", Model: model, Asked: asked,
				Reason: "the vendor documents no thinking level for this model, which thinks at its own depth",
			})
		}
		return
	}

	switch {
	case tc.ThinkingLevel != "":
		reportGoogleAILevel(warn, model, opts, string(tc.ThinkingLevel), noBudget)
	case tc.ThinkingBudget != nil:
		reportGoogleAIBudget(warn, model, cfg, int(*tc.ThinkingBudget))
	}
}

func reportGoogleAILevel(warn *llms.Warnings, model string, opts llms.CallOptions, sent string, noBudget bool) {
	cfg := opts.Reasoning
	if noBudget && cfg.Effort != "" {
		warn.Add(llms.Warning{
			Kind: llms.WarningDrop, Option: "WithReasoning", Model: model,
			Asked: strconv.Itoa(cfg.Tokens) + " tokens", Reason: "the model takes a thinking level, and the call names one beside the budget",
		})
		noBudget = false
	}
	asked := askedDepth(cfg, opts.GetMaxTokens(), noBudget)
	if (cfg.Effort != "" || noBudget) && !strings.EqualFold(asked, sent) {
		warn.Add(llms.Warning{
			Kind: llms.WarningSubstitute, Option: "WithReasoning", Model: model,
			Asked: asked, Sent: sent,
			Reason: "the door sends only the thinking levels it records this model as accepting",
		})
	}
}

func reportGoogleAIBudget(warn *llms.Warnings, model string, cfg *llms.ReasoningConfig, sent int) {
	if !cfg.HasExplicitTokens() {
		if cfg.Effort != "" {
			warn.Add(llms.Warning{
				Kind: llms.WarningSubstitute, Option: "WithReasoning", Model: model,
				Asked: string(cfg.Effort), Sent: strconv.Itoa(sent) + " tokens",
				Reason: "the door turns the effort into the thinking budget this model takes",
			})
		}
		return
	}
	if cfg.Effort != "" {
		warn.Add(llms.Warning{
			Kind: llms.WarningDrop, Option: "WithReasoning", Model: model, Asked: string(cfg.Effort),
			Reason: "the vendor takes a thinking level or a thinking budget in one request, and the call names a budget",
		})
	}
	if sent != cfg.Tokens {
		warn.Add(llms.Warning{
			Kind: llms.WarningClamp, Option: "WithReasoning", Model: model,
			Asked: strconv.Itoa(cfg.Tokens), Sent: strconv.Itoa(sent),
			Reason: "the thinking budget is held inside the model's range and below two thirds of the answer limit",
		})
	}
}

func reportGoogleAIDisableFloor(warn *llms.Warnings, model string, tc *genai.ThinkingConfig) {
	if tc == nil || tc.ThinkingLevel == "" || reasoning.GeminiTogglesThinkingByLevel(model) {
		return
	}
	warn.AddOffFloor(model, strings.ToLower(string(tc.ThinkingLevel)))
}

const extraBodyUnread = "the door builds its request through a vendor SDK and has nowhere to merge them"
