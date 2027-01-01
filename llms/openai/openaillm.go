package openai

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/vxcontrol/langchaingo/callbacks"
	"github.com/vxcontrol/langchaingo/internal/modelinfo"
	"github.com/vxcontrol/langchaingo/internal/toolcall"
	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/openai/internal/openaiclient"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

type ChatMessage = openaiclient.ChatMessage

type LLM struct {
	CallbacksHandler callbacks.Handler
	client           *openaiclient.Client
	host             string

	openAIServed             bool
	servesResponses          bool
	daybreak                 Daybreak
	structuredOutputFallback bool
	servesOllama             bool
	models                   *modelinfo.Cache[vendorReport]
	refusals                 *sync.Map
	met                      map[string]bool
}

const (
	RoleSystem    = "system"
	RoleAssistant = "assistant"
	RoleUser      = "user"
	RoleFunction  = "function"
	RoleTool      = "tool"
)

var _ llms.Model = (*LLM)(nil)

// New returns a new OpenAI LLM.
func New(opts ...Option) (*LLM, error) {
	opt, c, err := newClient(opts...)
	if err != nil {
		return nil, err
	}
	llm := &LLM{
		client:                   c,
		CallbacksHandler:         opt.callbackHandler,
		host:                     hostnameFromURL(opt.baseURL),
		openAIServed:             ServedByOpenAI(opt.baseURL),
		servesResponses:          ServesResponses(opt.baseURL, opt.apiType),
		daybreak:                 opt.daybreak,
		structuredOutputFallback: opt.structuredOutputFallback,
		servesOllama:             serverAddress(opt.baseURL).Port() == "11434",
		refusals:                 &sync.Map{},
	}
	if !opt.noModelLookup {
		llm.models = modelinfo.New[vendorReport](modelinfo.DefaultTTL)
	}
	return llm, err
}

// Call requests a completion for the given prompt.
func (o *LLM) Call(ctx context.Context, prompt string, options ...llms.CallOption) (string, error) {
	return llms.GenerateFromSinglePrompt(ctx, o, prompt, options...)
}

// Create Text to Speech.
func (o *LLM) GenerateTTS(ctx context.Context, input string, options ...llms.CallOption) ([]byte, error) {
	if input == "" {
		return nil, fmt.Errorf("input is empty")
	}

	opts := llms.CallOptions{}
	for _, opt := range options {
		opt(&opts)
	}

	req := &openaiclient.TTSRequest{
		Input:          input,
		Model:          opts.GetModel(),
		Voice:          opts.GetVoice(),
		ResponseFormat: opts.GetResponseFormat(),
		Speed:          opts.GetSpeed(),
	}

	if req.Model != string(openaiclient.TTS1) && req.Model != string(openaiclient.TTS1HD) {
		req.Model = string(openaiclient.TTS1)
	}

	result, err := o.client.CreateTTS(ctx, req)
	if err != nil {
		return nil, err
	}

	return result, nil
}

// GenerateContent implements the Model interface.
func (o *LLM) GenerateContent(ctx context.Context, messages []llms.MessageContent, options ...llms.CallOption) (resp *llms.ContentResponse, err error) { //nolint:lll,nonamedreturns
	// Emit exactly one closing callback for the call: HandleLLMError on any error
	// (transport, config or a structured-output validation failure), otherwise
	// HandleLLMGenerateContentEnd — consistent across every provider adapter.
	if o.CallbacksHandler != nil {
		o.CallbacksHandler.HandleLLMGenerateContentStart(ctx, messages)
		defer func() {
			if err != nil {
				o.CallbacksHandler.HandleLLMError(ctx, err)
			} else {
				o.CallbacksHandler.HandleLLMGenerateContentEnd(ctx, resp)
			}
		}()
	}

	opts := llms.CallOptions{}
	for _, opt := range options {
		opt(&opts)
	}
	messages = llms.WithoutCacheMarkers(messages)

	req, result, warn, err := o.askUntilTaken(ctx, messages, &opts)
	if err != nil {
		err = vendorRefusal(err)
		if result == nil || len(result.Choices) == 0 {
			return nil, warn.Explain(err)
		}
		return o.partialWithTruncation(result, warn, opts, err)
	}
	if len(result.Choices) == 0 {
		return nil, ErrEmptyResponse
	}
	if o.emulatesStructuredOutput(o.effectiveModel(opts), opts) {
		unwrapEmulatedAnswers(result)
	}

	response := o.processResponse(result, warn, o.effectiveModel(opts))
	normalizeArguments(response)

	if refusal, choice := refusalFrom(result); refusal != nil {
		if opts.StructuredOutput != nil {
			return response, &ErrStructuredOutputRefusal{
				Model:   o.effectiveModel(opts),
				Choice:  choice,
				Refusal: refusal.Message,
				cause:   refusal,
			}
		}
		return response, refusal
	}

	if err := llms.CheckTruncation(response, opts); err != nil {
		return response, err
	}
	if toolsOnTheWire(req) && slices.ContainsFunc(response.Choices, callLeftInTheText) {
		return response, llms.ErrToolCallUnparsed
	}

	// When structured output was requested, validate each normal-final choice
	// against the original schema. The response is still returned alongside the
	// typed error so callers keep usage and diagnostics.
	if err := o.validateStructuredResponse(result, opts); err != nil {
		return response, err
	}

	return response, nil
}

func (o *LLM) ask(ctx context.Context, messages []llms.MessageContent, opts *llms.CallOptions) (
	req *openaiclient.ChatRequest, result *openaiclient.ChatCompletionResponse, warn *llms.Warnings, err error,
) {
	warn, responses, err := o.prepareCall(messages, opts)
	if err != nil {
		return nil, nil, nil, err
	}
	req, err = o.buildRequest(ctx, messages, *opts, warn, responses)
	if err != nil {
		return nil, nil, nil, err
	}
	result, err = o.send(ctx, messages, req, warn, responses)
	return req, result, warn, err
}

func (o *LLM) buildRequest(
	ctx context.Context, messages []llms.MessageContent, opts llms.CallOptions, warn *llms.Warnings, responses bool,
) (*openaiclient.ChatRequest, error) {
	if err := o.checkClaudeToolChoice(opts, warn); err != nil {
		return nil, err
	}
	model := o.effectiveModel(opts)
	rules := &vendorRules{
		model: model, vendor: reasoning.HostVendor(o.host),
		lookup: func() vendorReport { return o.vendorReport(ctx, model) },
	}
	chatMsgs, err := o.messagesOnTheWire(messages, model, rules)
	if err != nil {
		return nil, err
	}
	reportOpenAIUnread(warn, model, opts)
	req, err := o.createChatRequest(chatMsgs, opts, warn, responses, rules)
	if err != nil {
		return nil, err
	}
	rules.addInherited(warn)
	return req, nil
}

func (o *LLM) checkClaudeToolChoice(opts llms.CallOptions, warn *llms.Warnings) error {
	model := o.effectiveModel(opts)
	extra := llms.ExtraBody(opts)
	if choice, set := extra["tool_choice"]; set {
		opts.ToolChoice = openaiclient.MergedValue(opts.ToolChoice, choice)
	}
	thinking, _ := openaiclient.MergedValue(nil, extra["thinking"]).(map[string]any)
	if thinking["type"] == "enabled" && reasoning.ClaudeSupportsThinking(model) &&
		llms.ForcesToolUse(opts.ToolChoice) && llms.OffersTools(opts) {
		return &reasoning.ErrForcedToolUseWithThinking{Model: model}
	}
	sendsBudget := (o.client.UseReasoningMaxTokens && opts.Reasoning.HasExplicitTokens()) || o.sendsClaudeBudget(model, opts)
	return llms.CheckClaudeToolChoice(model, opts, sendsBudget, warn)
}

func (o *LLM) messagesOnTheWire(messages []llms.MessageContent, model string, rules *vendorRules) ([]*ChatMessage, error) {
	chatMsgs, err := o.convertMessages(messages, model, rules)
	if err != nil {
		return nil, err
	}
	if o.host == anthropicAPIHost {
		for _, msg := range chatMsgs {
			msg.ToolCallID = toolcall.SpelledID(msg.ToolCallID)
			for i := range msg.ToolCalls {
				msg.ToolCalls[i].ID = toolcall.SpelledID(msg.ToolCalls[i].ID)
			}
		}
	}
	last := len(chatMsgs) - 1
	if err := llms.CheckClaudePrefill(model, last >= 0 && chatMsgs[last].Role == RoleAssistant); err != nil {
		return nil, err
	}
	return chatMsgs, nil
}

// convertMessages converts LangChain messages to OpenAI chat messages.
func (o *LLM) convertMessages(messages []llms.MessageContent, model string, rules *vendorRules) ([]*ChatMessage, error) {
	chatMsgs, besideResults := make([]*ChatMessage, 0, len(messages)), []*ChatMessage(nil)
	for _, mc := range messages {
		if mc.Role != llms.ChatMessageTypeTool {
			chatMsgs, besideResults = append(chatMsgs, besideResults...), nil
		}
		msg := &ChatMessage{MultiContent: mc.Parts}

		if err := o.setMessageRole(msg, mc); err != nil {
			return nil, err
		}

		newParts, toolCalls, toolCallResponses := ExtractToolParts(msg)
		newParts, err := binaryAsImageURLs(newParts)
		if err != nil {
			return nil, err
		}
		msg.MultiContent = newParts
		msg.ToolCalls = toolCallsFromToolCalls(toolCalls)

		if o.client != nil && o.client.PreserveReasoningContent && msg.Role == RoleAssistant {
			switch {
			case reasoning.ServedByMistral(model):
				thinking := extractReasoningContent(mc.Parts)
				if thinking != "" && o.reachesMistral(model) &&
					(reasoning.ReplaysThinkingInContent(model) || rules.mistralReasons()) {
					msg.Thinking = thinking
				}
			case reasoning.ReplaysReasoningInThinkTags(model):
				msg.MultiContent = withThinkTags(msg.MultiContent, extractReasoningContent(mc.Parts))
			case len(toolCalls) > 0 || reasoning.ReplaysReasoningOnEveryTurn(model):
				msg.ReasoningContent = extractReasoningContent(mc.Parts)
				msg.KeepsEmptyReasoning = reasoning.ReplaysEmptyReasoning(model)
				if msg.ReasoningContent == "" && len(toolCalls) > 0 && reasoning.NeedsReasoningOnToolTurns(model) {
					msg.ReasoningContent = " "
				}
			}
		}
		if o.sendsThinkingBlocks(model) && msg.Role == RoleAssistant {
			msg.ThinkingBlocks = signedThinkingBlocks(mc.Parts, model)
		}
		if reasoning.MovesToolsToResponses(model, o.host) && msg.Role == RoleAssistant {
			msg.ReasoningItems = encryptedReasoningItems(mc.Parts)
		}

		switch {
		case len(msg.MultiContent)+len(msg.ToolCalls)+len(msg.ThinkingBlocks)+len(msg.ReasoningItems) == 0:
		case msg.Role == RoleTool:
			msg.Role = RoleUser
			besideResults = append(besideResults, msg)
		default:
			chatMsgs = append(chatMsgs, msg)
		}

		for _, toolCallResponse := range toolCallResponses {
			chatMsgs = append(chatMsgs, &ChatMessage{
				Role:       RoleTool,
				Content:    toolCallResponse.Content,
				Name:       toolCallResponse.Name,
				ToolCallID: toolCallResponse.ToolCallID,
			})
		}
	}

	return append(chatMsgs, besideResults...), nil
}

// setMessageRole sets the appropriate role for a message and handles special cases.
func (o *LLM) setMessageRole(msg *ChatMessage, mc llms.MessageContent) error {
	switch mc.Role {
	case llms.ChatMessageTypeSystem:
		msg.Role = RoleSystem
	case llms.ChatMessageTypeAI:
		msg.Role = RoleAssistant
	case llms.ChatMessageTypeHuman:
		msg.Role = RoleUser
	case llms.ChatMessageTypeGeneric:
		msg.Role = RoleUser
	case llms.ChatMessageTypeFunction:
		msg.Role = RoleFunction
		return o.handleFunctionMessage(msg, mc)
	case llms.ChatMessageTypeTool:
		msg.Role = RoleTool
		return o.handleToolMessage(mc)
	default:
		return fmt.Errorf("role %v not supported", mc.Role)
	}
	return nil
}

// handleFunctionMessage handles function messages.
func (o *LLM) handleFunctionMessage(msg *ChatMessage, mc llms.MessageContent) error {
	if len(mc.Parts) != 1 {
		return fmt.Errorf("expected exactly one part for role %v, got %v", mc.Role, len(mc.Parts))
	}

	switch p := mc.Parts[0].(type) {
	case llms.ToolCallResponse:
		msg.ToolCallID = p.ToolCallID
		msg.Name = p.Name
		msg.Content = p.Content
	default:
		return fmt.Errorf("expected part of type ToolCallResponse for role %v, got %T",
			mc.Role, mc.Parts[0])
	}

	return nil
}

// handleToolMessage handles tool messages and returns complete tool response messages.
func (o *LLM) handleToolMessage(mc llms.MessageContent) error {
	for _, p := range mc.Parts {
		switch tr := p.(type) {
		case llms.ToolCallResponse:
			if tr.ToolCallID == "" || tr.Name == "" {
				return fmt.Errorf("tool call ID or name is empty for part %v", tr)
			}
		case llms.TextContent:
			// ignore text content, it should be handled on ExtractToolParts call
		default:
			return fmt.Errorf("expected part of type ToolCallResponse for role %v, got %T", mc.Role, tr)
		}
	}

	return nil
}

// createChatRequest creates an OpenAI chat request with the given parameters.
func (o *LLM) createChatRequest(
	chatMsgs []*ChatMessage, opts llms.CallOptions, warn *llms.Warnings, responses bool, rules *vendorRules,
) (*openaiclient.ChatRequest, error) {
	req := &openaiclient.ChatRequest{
		Model:                opts.GetModel(),
		StopWords:            opts.StopWords,
		Messages:             chatMsgs,
		StreamingFunc:        opts.StreamingFunc,
		Temperature:          opts.Temperature,
		TopK:                 opts.TopK,
		TopP:                 opts.TopP,
		MinP:                 opts.MinP,
		N:                    opts.N,
		FrequencyPenalty:     opts.FrequencyPenalty,
		PresencePenalty:      opts.PresencePenalty,
		RepetitionPenalty:    opts.RepetitionPenalty,
		Verbosity:            opts.Verbosity,
		LogProbs:             opts.LogProbs != nil && *opts.LogProbs || derefInt(opts.TopLogProbs) > 0,
		TopLogProbs:          derefInt(opts.TopLogProbs),
		ToolChoice:           toolChoiceForTheToolsOffered(opts, o.effectiveModel(opts), warn),
		FunctionCallBehavior: openaiclient.FunctionCallBehavior(opts.FunctionCallBehavior),
		Seed:                 opts.Seed,
		Metadata:             opts.Metadata,
		WebSearchOptions:     webSearchOptionsFromCallOptions(opts.WebSearchOptions),
		ExtraBody:            getExtraBody(&opts),
	}

	model := o.effectiveModel(opts)
	dropFieldsTheModelTakesNot(req, model, o.host, o.servedByOpenAI() && !responses, warn)
	dropRefusedFields(req, reasoning.RefusedChatFields(model, o.host), model, warn)
	if reasoning.ServedBy(model, o.host) == reasoning.VendorMistral {
		req.RandomSeed, req.Seed = req.Seed, nil
	}
	if o.takesPromptCacheKey(model) {
		req.PromptCacheKey = opts.PromptCacheKey
	}

	opts = o.yieldTheDepthToAnExtraBodyOff(model, opts, warn)
	opts, err := o.keepToWhatAnswersWithoutAStream(model, opts, warn)
	if err != nil {
		return nil, err
	}
	if reasoning.DashScopeThinkingNeedsFlag(model, o.host) && opts.Reasoning.ResolveMode() == llms.ReasoningOn {
		thinkingOn := true
		req.EnableThinking = &thinkingOn
	}

	if isLegacyMaxTokensField(&opts) || reasoning.UsesLegacyMaxTokens(model, o.host) {
		req.MaxTokens = opts.MaxTokens
	} else {
		req.MaxCompletionTokens = opts.MaxTokens
	}

	setJSONMode(req, model, o.host, opts, warn)

	// add tools from functions and tool definitions
	if err := o.addToolsToRequest(req, opts, warn, responses); err != nil {
		return nil, err
	}
	o.withholdToolsInsteadOfNone(req, opts, model, warn)

	setClientResponseFormat(req, model, o.host, o.client.ResponseFormat, warn)

	// per-call schema-constrained structured output takes precedence over JSONMode
	// and conflicts with a client-level response format.
	if err := o.setStructuredOutput(req, opts, warn); err != nil {
		return nil, err
	}

	wireEffort, err := o.setReasoning(req, opts, warn, responses, rules)
	if err != nil {
		return nil, err
	}
	thinks := sync.OnceValue(func() bool { return o.thinks(req, o.effectiveModel(opts), opts, wireEffort, rules) })
	if err := o.refuseAForcedChoiceTheVendorRejects(req, opts, thinks, warn); err != nil {
		return nil, err
	}
	o.applySamplingPolicy(req, opts, thinks, warn)
	o.placeCacheLayout(req, opts.CacheLayout, model, warn)

	return req, nil
}

func (o *LLM) keepToWhatAnswersWithoutAStream(
	model string, opts llms.CallOptions, warn *llms.Warnings,
) (llms.CallOptions, error) {
	if opts.StreamingFunc != nil {
		return opts, nil
	}
	if reasoning.DashScopeStreamsOnly(model, o.host) {
		return opts, &reasoning.ErrThinkingRequiresStream{Model: model}
	}
	if reasoning.DashScopeThinkingRequiresStream(model, o.host) {
		extra := llms.ExtraBody(opts)
		extraOn, extraOff := llms.ExtraBodyThinking(model, o.host, extra)
		switchedOff := extraOff || opts.Reasoning.IsDisabled()
		budgeted := openaiclient.MergedValue(nil, extra["thinking_budget"]) != nil
		if extraOn || (budgeted && !switchedOff) || opts.Reasoning.ResolveMode() == llms.ReasoningOn {
			return opts, &reasoning.ErrThinkingRequiresStream{Model: model}
		}
		if !switchedOff {
			warn.Add(llms.Warning{
				Kind: llms.WarningSubstitute, Option: "WithStreamingFunc", Model: model,
				Asked: "the model's default thinking", Sent: "thinking off",
				Reason: "Model Studio serves this model's thinking only on a streaming call",
			})
		}
		opts.Reasoning = &llms.ReasoningConfig{Mode: llms.ReasoningOff}
	}
	return opts, nil
}

func (o *LLM) yieldTheDepthToAnExtraBodyOff(model string, opts llms.CallOptions, warn *llms.Warnings) llms.CallOptions {
	if opts.Reasoning.ResolveMode() != llms.ReasoningOn || reasoning.ServedBy(model, o.host) != reasoning.VendorDashScope ||
		!theModelHonoursAnOff(model, reasoning.DashScopeRoute(model, o.host)) {
		return opts
	}
	if _, off := llms.ExtraBodyThinking(model, o.host, llms.ExtraBody(opts)); !off {
		return opts
	}
	asked := string(opts.Reasoning.Effort)
	if asked == "" || asked == string(llms.ReasoningNone) {
		asked = strconv.Itoa(opts.Reasoning.Tokens) + " tokens"
	}
	warn.Add(llms.Warning{
		Kind: llms.WarningDrop, Option: "WithReasoning", Model: model,
		Asked: asked, Reason: "the extra body switches thinking off",
	})
	opts.Reasoning = nil
	return opts
}

func (o *LLM) refuseAForcedChoiceTheVendorRejects(
	req *openaiclient.ChatRequest, opts llms.CallOptions, thinks func() bool, warn *llms.Warnings,
) error {
	if !llms.OffersTools(opts) {
		return nil
	}
	choice := req.ToolChoice
	if fromExtraBody, set := llms.ExtraBody(opts)["tool_choice"]; set {
		choice = openaiclient.MergedValue(req.ToolChoice, fromExtraBody)
	}
	name, forced := llms.ForcedToolName(choice)
	if !forced {
		return nil
	}
	model := o.effectiveModel(opts)
	named := name != ""
	refusal := &reasoning.ErrForcedToolChoiceUnsupported{Model: model, Choice: cmp.Or(name, "required")}
	switch {
	case reasoning.ServedByZAI(model, o.host),
		reasoning.RejectsForcedToolChoiceWhileThinking(model, o.host, named) && thinks():
		return refusal
	case !named && reasoning.RejectsRequiredToolChoice(model, o.host):
		if warn.KeepRefusal(model, "WithToolChoice", refusal.Choice, refusal.Choice, refusal) {
			return refusal
		}
	}
	return nil
}

func (o *LLM) withholdToolsInsteadOfNone(
	req *openaiclient.ChatRequest, opts llms.CallOptions, model string, warn *llms.Warnings,
) {
	if !llms.OffersTools(opts) || !reasoning.ServedByZAI(model, o.host) {
		return
	}
	choice, inExtraBody := req.ExtraBody["tool_choice"]
	if !inExtraBody {
		choice = req.ToolChoice
	}
	if kind, _ := llms.ClassifyToolChoice(choice); kind != llms.ToolChoiceNone {
		return
	}
	req.Tools, req.ToolChoice = nil, nil
	if _, toolsInExtraBody := req.ExtraBody["tools"]; inExtraBody || toolsInExtraBody {
		req.ExtraBody = maps.Clone(req.ExtraBody)
		delete(req.ExtraBody, "tool_choice")
		delete(req.ExtraBody, "tools")
	}
	warn.Add(llms.Warning{
		Kind: llms.WarningSubstitute, Option: "WithToolChoice", Model: model,
		Asked: "none", Sent: "no tools",
		Reason: "Z.ai takes only tool_choice auto, so the tools stay off the request",
	})
}

func (o *LLM) thinks(
	req *openaiclient.ChatRequest, model string, opts llms.CallOptions, wireEffort string, rules *vendorRules,
) bool {
	route := reasoning.DashScopeRoute(model, o.host)
	switch on, off := llms.ExtraBodyThinking(model, o.apiHost(), llms.ExtraBody(opts)); {
	case on:
		return true
	case off:
		return !theModelHonoursAnOff(model, route)
	}
	if req.EnableThinking != nil {
		return *req.EnableThinking
	}
	if reasoning.DashScopeGuestThinkingEnabledByFlag(route) {
		return false
	}
	if isThinkingOnTheWire(wireEffort) {
		if thinks, reported := rules.thinks(); reported {
			return thinks
		}
	}
	return reasoning.IsReasoningModel(route) && !rules.thinksNever() &&
		(thinkingRunsWithoutTheExtraBody(model, opts, wireEffort) || o.leavesThinkingOn(req, route, opts))
}

func (o *LLM) leavesThinkingOn(req *openaiclient.ChatRequest, route string, opts llms.CallOptions) bool {
	return opts.Reasoning.IsDisabled() && req.ReasoningEffort == nil && req.Reasoning == nil && req.Thinking == nil &&
		reasoning.ResolveOff(route, reasoning.ProviderOpenAI) == reasoning.OffUnsupported
}

func theModelHonoursAnOff(model, route string) bool {
	_, inherited := reasoning.InheritedModel(model)
	return inherited || reasoning.ResolveOff(route, reasoning.ProviderOpenAI) != reasoning.OffUnsupported
}

func dropFieldsTheModelTakesNot(req *openaiclient.ChatRequest, model, host string, openAIChat bool, warn *llms.Warnings) {
	if reasoning.RejectsPenalties(model) || reasoning.GeminiTakesNoPenalties(model, !reasoning.OnTheGeminiAPI(model, host)) {
		const refused = "the door does not send the penalties on this model family"
		addNonZeroChange(warn, "WithFrequencyPenalty", model, refused, req.FrequencyPenalty, nil)
		addNonZeroChange(warn, "WithPresencePenalty", model, refused, req.PresencePenalty, nil)
		req.FrequencyPenalty = nil
		req.PresencePenalty = nil
	}
	if reasoning.RejectsTopK(model) && req.TopK != nil {
		addTopKChange(warn, model, refusedByEndpoint, req.TopK, nil)
		req.TopK = nil
	}
	if (reasoning.TakesNoTopK(model, host) || reasoning.SamplesAsDeepSeek(model, host) ||
		reasoning.DashScopeTakesNoTopK(reasoning.DashScopeRoute(model, host))) && req.TopK != nil {
		addTopKChange(warn, model, "the vendor's API has no top_k field", req.TopK, nil)
		req.TopK = nil
	}
	refusesN := reasoning.OpenAIRejectsN(model) || reasoning.GeminiTakesNoCandidatesOrPenalties(model) ||
		reasoning.FixesSampling(model, host) && reasoning.ServedBy(model, host) != reasoning.VendorUnknown
	if req.N != nil && (refusesN || reasoning.ServedByDeepSeek(model, host) || openAIChat && *req.N == 1) {
		if *req.N > 1 {
			reason := "the vendor's API has no n field"
			if refusesN {
				reason = "the model writes one answer and refuses n"
			}
			warn.AddIntChange("WithN", model, reason, req.N, nil)
		}
		req.N = nil
	}
	if reasoning.RejectsRepetitionPenalty(model) && req.RepetitionPenalty != nil {
		addNonZeroChange(warn, "WithRepetitionPenalty", model, refusedByEndpoint, req.RepetitionPenalty, nil)
		req.RepetitionPenalty = nil
	}
	if reasoning.DashScopeTakesNoRepetitionPenalty(reasoning.DashScopeRoute(model, host)) && req.RepetitionPenalty != nil {
		addNonZeroChange(warn, "WithRepetitionPenalty", model, "the vendor does not take this field on the model", req.RepetitionPenalty, nil)
		req.RepetitionPenalty = nil
	}
}

func dropRefusedFields(req *openaiclient.ChatRequest, fields []string, model string, warn *llms.Warnings) {
	const reason = "the vendor refuses the field on this model"
	dropFloat := func(option string, value **float64) {
		addNonZeroChange(warn, option, model, reason, *value, nil)
		*value = nil
	}
	for _, field := range fields {
		switch field {
		case "temperature":
			warn.AddSamplingChange("WithTemperature", model, reason, req.Temperature, nil, 1)
			req.Temperature = nil
		case "top_p":
			warn.AddSamplingChange("WithTopP", model, reason, req.TopP, nil, 1)
			req.TopP = nil
		case "min_p":
			dropFloat("WithMinP", &req.MinP)
		case "repetition_penalty":
			dropFloat("WithRepetitionPenalty", &req.RepetitionPenalty)
		case "frequency_penalty":
			dropFloat("WithFrequencyPenalty", &req.FrequencyPenalty)
		case "presence_penalty":
			dropFloat("WithPresencePenalty", &req.PresencePenalty)
		case "top_k":
			addTopKChange(warn, model, reason, req.TopK, nil)
			req.TopK = nil
		case "seed":
			warn.AddIntChange("WithSeed", model, reason, req.Seed, nil)
			req.Seed = nil
		case "logprobs":
			if req.LogProbs {
				warn.Add(llms.Warning{Kind: llms.WarningDrop, Option: "WithLogProbs", Model: model, Asked: "true", Reason: reason})
			}
			req.LogProbs, req.TopLogProbs = false, 0
		}
	}
}

// effectiveModel resolves the model the request runs on: a per-call model wins,
// then the client default, and finally the package default the client itself
// substitutes on the wire — so capability decisions (reasoning-off, effort clamp,
// temperature pinning) key off the same model the API will actually use.
func (o *LLM) effectiveModel(opts llms.CallOptions) string {
	if m := opts.GetModel(); m != "" {
		return m
	}
	if o.client.Model != "" {
		return o.client.Model
	}
	return openaiclient.DefaultChatModel
}

func wireEffortOf(sent bool, effort llms.ReasoningEffort) string {
	if !sent {
		return ""
	}
	return string(effort)
}

// setReasoning writes the reasoning fields and reports the effort that reached the wire.
func (o *LLM) setReasoning(
	req *openaiclient.ChatRequest, opts llms.CallOptions, warn *llms.Warnings, responses bool, rules *vendorRules,
) (string, error) {
	model := o.effectiveModel(opts)
	toolsRule := reasoning.EffortToolsFree
	if toolsOnTheWire(req) && !responses {
		toolsRule = o.toolsRule(model)
	}

	mode := opts.Reasoning.ResolveMode()
	pickedForTheCaller := opts.Reasoning.DelegatesDepth() && o.claudeThinksOnlyAtAnAskedDepth(model)
	if opts.Reasoning.DelegatesDepth() && !pickedForTheCaller {
		mode = llms.ReasoningDefault
	}
	switch mode { //nolint:exhaustive // ReasoningOn is handled by the code after the switch
	case llms.ReasoningDefault:
		return o.setDeferredReasoning(req, opts, toolsRule, warn), nil
	case llms.ReasoningOff:
		return "", o.setReasoningOff(req, opts, toolsRule, warn, rules)
	}

	if rules.thinksNever() {
		reportOpenAIReasoning(warn, model, opts.Reasoning, req, false)
		return "", nil
	}
	req.ChatTemplateKwargs = o.templateSwitchedOn(model, opts.Reasoning.Adaptive, warn)
	acceptsEffort, caps, effortsReported := o.effortsFor(model, rules)
	endsOnResponses := responses || toolsOnTheWire(req) && reasoning.MovesToolsToResponses(model, o.host)
	reasoningEffort := o.clampEffort(model, opts, caps, endsOnResponses)
	reasoningTokens := opts.Reasoning.GetTokens(opts.GetMaxTokens())
	sendsEffort := acceptsEffort && reasoningEffort != llms.ReasoningNone
	if toolsRule != reasoning.EffortToolsFree && reasoning.EffortWithTools(reasoning.RouteOn(model, o.host)) != reasoning.EffortToolsFree {
		if o.sendsBudgetInsteadOfEffort(model, opts, reasoningTokens) {
			sendsEffort = false
		} else if refusal := (&reasoning.ErrEffortWithTools{Model: model, Effort: string(reasoningEffort)}); warn.KeepRefusal(
			model, "WithReasoning", string(reasoningEffort), string(reasoningEffort), refusal) {
			return "", refusal
		}
	}
	if o.yieldsToTheDepthOfTheExtraBody(model, opts, reasoningEffort, warn) {
		return wireEffortOf(true, reasoningEffort), nil
	}
	if o.writeVendorBudget(req, opts, reasoningTokens, warnCtx{model, warn}) {
		reportOpenAIReasoning(warn, model, opts.Reasoning, req, effortsReported)
		return wireEffortOf(true, reasoningEffort), nil
	}
	if o.budgetHasNoField(model, opts) {
		refusal := &reasoning.ErrThinkingBudgetUnsupported{Model: model}
		if warn.KeepRefusal(model, "WithReasoning", strconv.Itoa(opts.Reasoning.Tokens)+" tokens", "", refusal) {
			return "", refusal
		}
		return "", nil
	}
	budget, effortBudget := budgetsFor(model, opts, reasoningEffort, reasoningTokens)
	wire := o.writeEffort(req, sendsEffort, reasoningEffort, budget, effortBudget, warnCtx{model, warn})
	reportOpenAIReasoning(warn, model, opts.Reasoning, req, effortsReported)
	reportDelegatedDepth(warn, model, pickedForTheCaller, wire)
	return wire, nil
}

func (o *LLM) clampEffort(
	model string, opts llms.CallOptions, caps reasoning.OpenAIReasoningCaps, responses bool,
) llms.ReasoningEffort {
	route := reasoning.RouteOn(model, o.host)
	effort := string(opts.Reasoning.GetEffort(opts.GetMaxTokens()))
	effort = caps.ClampEffort(reasoning.ChatTemplateEffort(route, effort))
	if !responses {
		effort = reasoning.OpenAIChatEffort(route, effort)
	}
	effort = reasoning.DashScopeGuestEffort(reasoning.DashScopeRoute(model, o.host), effort)
	effort = reasoning.GeminiClampEffort(route, effort)
	if effort == "minimal" && reasoning.DeepSeekOnMiniMax(model, o.host) {
		effort = "low"
	}
	return llms.ReasoningEffort(reasoning.ClaudeClampEffort(model, effort, reasoning.ProviderOpenAI))
}

// effortsFor reports whether the model takes reasoning_effort here, the efforts it
// takes, and whether the vendor's API reported them.
func (o *LLM) effortsFor(model string, rules *vendorRules) (bool, reasoning.OpenAIReasoningCaps, bool) {
	route := reasoning.RouteOn(model, o.host)
	accepts := reasoning.AcceptsEffortWire(route)
	caps := reasoning.OpenAIReasoningCapsFor(route)
	if reasoning.ServedByMistral(model) && !o.reachesMistral(model) {
		caps = reasoning.OpenAIReasoningCaps{}
	}
	if rules.mistralReasons() && !accepts {
		accepts, caps = true, reasoning.MistralReasoningCaps()
	}
	efforts, reported := rules.efforts()
	if reported {
		caps = reasoning.ReportedCaps(efforts)
		accepts = accepts && len(caps.Efforts) > 0
	}
	return accepts, caps, reported
}

func (o *LLM) toolsRule(model string) reasoning.EffortToolsRule {
	if o.refuses(model, thinkingBesideTools) {
		return reasoning.EffortToolsDisable
	}
	if !o.servedByOpenAI() && !reasoning.PublicProviderHost(o.host) {
		return reasoning.EffortToolsFree
	}
	return reasoning.EffortWithTools(reasoning.RouteOn(model, o.host))
}

func extraBodySetsEffort(opts llms.CallOptions) bool {
	extra := llms.ExtraBody(opts)
	return extra["reasoning_effort"] != nil || extra["reasoning"] != nil
}

func (o *LLM) writeThinkingOffBesideTools(req *openaiclient.ChatRequest, model string, delegated bool, warn *llms.Warnings) {
	o.writeDisableEffort(req)
	if delegated {
		reportDelegatedDepth(warn, model, delegated, reasoning.OpenAIDisableEffort)
		return
	}
	warn.Add(llms.Warning{
		Kind: llms.WarningSubstitute, Option: "WithTools", Model: model,
		Asked: "the model's default thinking", Sent: reasoning.OpenAIDisableEffort,
		Reason: "chat completions serves function tools on this model only with thinking off",
	})
}

func (o *LLM) setDeferredReasoning(
	req *openaiclient.ChatRequest, opts llms.CallOptions, toolsRule reasoning.EffortToolsRule, warn *llms.Warnings,
) string {
	model := o.effectiveModel(opts)
	delegated := opts.Reasoning.DelegatesDepth()
	if toolsRule == reasoning.EffortToolsDisable && !extraBodySetsEffort(opts) {
		o.writeThinkingOffBesideTools(req, model, delegated, warn)
		return reasoning.OpenAIDisableEffort
	}
	if delegated && o.sendsClaudeAdaptive(model) {
		if o.host == anthropicAPIHost {
			reportAdaptiveRefused(warn, model)
			return ""
		}
		if !o.sendsClaudeThinkingObject(model) {
			reportDelegatedDepth(warn, model, delegated, "")
			return ""
		}
		req.Thinking = &openaiclient.ThinkingOptions{Type: "adaptive", Display: "summarized"}
		return string(opts.Reasoning.GetEffort(opts.GetMaxTokens()))
	}
	if !delegated {
		return ""
	}
	route := reasoning.RouteOn(model, o.host)
	if reasoning.ChatTemplateSwitch(route) != "" {
		req.ChatTemplateKwargs = o.templateSwitchedOn(model, true, warn)
		return ""
	}
	if reasoning.ThinkingOptIn(model) {
		reportDelegatedDepth(warn, model, delegated, "")
	} else if !reasoning.IsReasoningModel(route) {
		warn.Add(llms.Warning{
			Kind: llms.WarningDrop, Option: "WithAdaptiveReasoning", Model: model,
			Asked: "adaptive", Reason: "the door sends no reasoning field on this model",
		})
	}
	return ""
}

func budgetsFor(
	model string, opts llms.CallOptions, effort llms.ReasoningEffort, tokens int,
) (budget, effortBudget int) {
	if opts.Reasoning.HasExplicitTokens() && tokens > 0 {
		budget = reasoning.ClaudeClampBudget(model, tokens)
	}
	if reasoning.ClaudeSpendsThinkingBudget(model) {
		effortBudget = llms.ReasoningEffortBudget(effort, opts.GetMaxTokens())
	}

	return budget, effortBudget
}

func (o *LLM) writeVendorBudget(req *openaiclient.ChatRequest, opts llms.CallOptions, tokens int, wc warnCtx) bool {
	if !opts.Reasoning.HasExplicitTokens() || tokens <= 0 {
		return false
	}
	takesBudget, sharesAnswerLimit := reasoning.DashScopeThinkingBudget(wc.model, o.host)
	switch {
	case takesBudget:
		budget := min(opts.Reasoning.Tokens, llms.MaxReasoningTokens)
		if sharesAnswerLimit && opts.GetMaxTokens() > 0 {
			budget = tokens
		}
		req.ThinkingBudget = &budget
		if req.MaxCompletionTokens != nil {
			req.MaxTokens, req.MaxCompletionTokens = req.MaxCompletionTokens, nil
		}
	case o.sendsClaudeBudget(wc.model, opts):
		budget := reasoning.ClaudeClampBudget(wc.model, tokens)
		req.Thinking = &openaiclient.ThinkingOptions{Type: "enabled", BudgetTokens: budget}
		o.raiseAnswerLimitForBudget(req, budget, wc)
	default:
		return false
	}
	return true
}

func (o *LLM) templateSwitchedOn(model string, adaptive bool, warn *llms.Warnings) map[string]any {
	argument := reasoning.ChatTemplateSwitch(reasoning.RouteOn(model, o.host))
	option, asked, mode := "WithReasoning", "on", "enabled"
	if adaptive {
		option, asked, mode = "WithAdaptiveReasoning", "adaptive", "adaptive"
	}
	switch {
	case argument == "":
		return nil
	case o.refuses(model, templateField):
		warn.Add(llms.Warning{
			Kind: llms.WarningDrop, Option: option, Model: model, Asked: asked,
			Reason: "the server refuses " + templateField + ", which turns the thinking of these weights on",
		})
		return nil
	}
	return map[string]any{argument: reasoning.ChatTemplateSwitchValue(argument, mode)}
}

func (o *LLM) yieldsToTheDepthOfTheExtraBody(
	model string, opts llms.CallOptions, effort llms.ReasoningEffort, warn *llms.Warnings,
) bool {
	takesBudget, _ := reasoning.DashScopeThinkingBudget(model, o.host)
	extra := llms.ExtraBody(opts)
	if !takesBudget || openaiclient.MergedValue(nil, extra["thinking_budget"]) == nil &&
		openaiclient.MergedValue(nil, extra["reasoning_effort"]) == nil {
		return false
	}
	asked := string(effort)
	if opts.Reasoning.HasExplicitTokens() {
		asked = strconv.Itoa(opts.Reasoning.Tokens) + " tokens"
	}
	warn.Add(llms.Warning{
		Kind: llms.WarningDrop, Option: "WithReasoning", Model: model, Asked: asked,
		Reason: "the extra body sets the depth of thinking, and Model Studio takes an effort or a budget, not both",
	})
	return true
}

func (o *LLM) budgetHasNoField(model string, opts llms.CallOptions) bool {
	if !opts.Reasoning.HasExplicitTokens() || o.client.ModernReasoningFormat && o.client.UseReasoningMaxTokens {
		return false
	}
	return reasoning.RefusesThinkingBudget(reasoning.RouteOn(model, o.host))
}

func (o *LLM) sendsClaudeBudget(model string, opts llms.CallOptions) bool {
	return o.sendsClaudeThinkingObject(model) &&
		opts.Reasoning.HasExplicitTokens() &&
		reasoning.ClaudeSpendsThinkingBudget(model) &&
		!reasoning.ResolveClaudeAdaptive(model, opts.Reasoning.Adaptive)
}

func (o *LLM) sendsClaudeAdaptive(model string) bool {
	return !o.client.ModernReasoningFormat &&
		reasoning.ClaudeSupportsThinking(model) &&
		reasoning.ResolveClaudeAdaptive(model, true) &&
		!reasoning.ClaudeThinkingDefaultsOn(model)
}

func (o *LLM) claudeThinksOnlyAtAnAskedDepth(model string) bool {
	return reasoning.ClaudeSupportsThinking(model) &&
		!reasoning.ClaudeThinkingDefaultsOn(model) &&
		!o.sendsClaudeAdaptive(model)
}

const anthropicAPIHost = "api.anthropic.com"

func (o *LLM) prepareCall(
	messages []llms.MessageContent, opts *llms.CallOptions,
) (warn *llms.Warnings, responses bool, err error) {
	model := o.effectiveModel(*opts)
	warn = &llms.Warnings{}
	if err := opts.ValidateReasoning(); err != nil {
		return nil, false, err
	}
	if err := llms.CheckToolCalls(messages); err != nil {
		return nil, false, err
	}
	toolsSent, err := warn.ToolsWithAFunction(model, opts.Tools)
	if err != nil {
		return nil, false, err
	}
	opts.Tools = toolsSent
	o.askForDaybreak(model, messages, opts, warn)
	responses = o.takesResponses(model, *opts)
	if len(opts.StopWords) > 0 && responses {
		refusal := &reasoning.ErrStopWordsUnsupported{Model: model}
		if warn.KeepRefusal(model, "WithStopWords", strings.Join(opts.StopWords, ", "), "", refusal) {
			return nil, false, refusal
		}
	} else if len(opts.StopWords) > 0 && reasoning.RejectsStop(model) && o.servedByTheModelsVendor(model) {
		refusal := &reasoning.ErrStopWordsUnsupported{Model: model}
		stop := strings.Join(opts.StopWords, ", ")
		if reasoning.GrokFamily(model) || warn.KeepRefusal(model, "WithStopWords", stop, stop, refusal) {
			return nil, false, refusal
		}
	}
	return warn, responses, nil
}

func (o *LLM) servedByOpenAI() bool {
	return o.openAIServed
}

func (o *LLM) apiHost() string {
	if o.servedByOpenAI() {
		return "api.openai.com"
	}
	return o.host
}

var promptCacheKeyVendors = []reasoning.Vendor{reasoning.VendorXAI, reasoning.VendorMistral, reasoning.VendorMoonshot}

func (o *LLM) takesPromptCacheKey(model string) bool {
	return o.servedByOpenAI() || slices.Contains(promptCacheKeyVendors, reasoning.ServedBy(model, o.host))
}

func (o *LLM) servedByTheModelsVendor(model string) bool {
	if reasoning.GrokFamily(model) {
		return reasoning.ServedBy(model, o.host) == reasoning.VendorXAI
	}
	return o.servedByOpenAI()
}

func (o *LLM) sendsClaudeThinkingObject(model string) bool {
	return !o.client.ModernReasoningFormat &&
		!reasoning.PublicProviderHost(o.host) &&
		reasoning.ClaudeThinkingObjectRoute(model)
}

func (o *LLM) sendsBudgetInsteadOfEffort(model string, opts llms.CallOptions, tokens int) bool {
	if !opts.Reasoning.HasExplicitTokens() || tokens <= 0 {
		return false
	}

	return reasoning.DashScopeTakesThinkingBudget(model) || o.client.UseReasoningMaxTokens
}

func (o *LLM) writeEffort(
	req *openaiclient.ChatRequest, sends bool, effort llms.ReasoningEffort, budget, effortBudget int,
	wc warnCtx,
) string {
	if !o.client.ModernReasoningFormat {
		if sends {
			req.ReasoningEffort = &effort
			o.raiseAnswerLimitForBudget(req, effortBudget, wc)
		}
		return wireEffortOf(sends, effort)
	}

	switch {
	case o.client.UseReasoningMaxTokens && budget > 0:
		req.Reasoning = &openaiclient.ReasoningOptions{MaxTokens: budget}
		o.raiseAnswerLimitForBudget(req, budget, wc)
	case sends:
		req.Reasoning = &openaiclient.ReasoningOptions{Effort: effort}
		o.raiseAnswerLimitForBudget(req, effortBudget, wc)
	}
	return wireEffortOf(sends, effort)
}

func (o *LLM) raiseAnswerLimitForBudget(req *openaiclient.ChatRequest, budget int, wc warnCtx) {
	for _, limit := range []**int{&req.MaxCompletionTokens, &req.MaxTokens} {
		if *limit == nil || **limit <= 0 {
			continue
		}
		raised := reasoning.ClaudeMaxTokensForBudget(budget, **limit)
		if raised != **limit {
			wc.sink.Add(llms.Warning{
				Kind: llms.WarningClamp, Option: "WithMaxTokens", Model: wc.model,
				Asked: strconv.Itoa(**limit), Sent: strconv.Itoa(raised),
				Reason: "the answer limit was raised to leave room for the thinking budget",
			})
		}
		*limit = &raised
	}
}

// setReasoningOff sends the model's explicit disable token so a reasoning model
// runs as a plain completion, or the lowest thinking level of a model that has no
// off switch; a model whose thinking this host cannot turn off returns a typed error.
func (o *LLM) setReasoningOff(
	req *openaiclient.ChatRequest, opts llms.CallOptions, toolsRule reasoning.EffortToolsRule, warn *llms.Warnings, rules *vendorRules,
) error {
	model := o.effectiveModel(opts)
	if rules.thinksNever() {
		return nil
	}
	if efforts, reported := rules.efforts(); reported {
		caps := reasoning.ReportedCaps(efforts)
		switch {
		case caps.CanDisable:
			o.writeDisableEffort(req)
		case len(caps.Efforts) > 0,
			reasoning.IsReasoningModel(model) && warn.KeepOffRefusal(model, reasoning.OffOmit):
			return &reasoning.ErrReasoningOffUnsupported{Model: model}
		}
		return nil
	}
	route := reasoning.RouteOn(model, o.host)
	off := reasoning.ResolveOff(route, reasoning.ProviderOpenAI)
	bestEffort := reasoning.OffIsBestEffort(model, o.host)
	if rules.mistralReasons() && off == reasoning.OffOmit && !reasoning.OffByOmission(model) ||
		reasoning.IsMistralLarge4(model) && !o.reachesMistral(model) && !o.onOpenRouter(model) ||
		bestEffort && reasoning.GeminiThinksAlways(model) {
		off = reasoning.OffEffortNone
	}
	unsent, alwaysThinks := "", false
	if !o.carriesOff(model, off) {
		off = reasoning.InheritedOffWire(route, reasoning.ProviderOpenAI)
		if !o.carriesOff(model, off) {
			off = reasoning.OffOmit
		}
		if warn.KeepOffRefusal(model, off) {
			alwaysThinks = reasoning.AlwaysThinks(route) || reasoning.NamedForThinking(model)
			if !bestEffort && (alwaysThinks || !reasoning.OffIsUndocumented(route, o.host)) {
				return &reasoning.ErrReasoningOffUnsupported{Model: model}
			}
			unsent = "this model always thinks"
			if !alwaysThinks {
				unsent = "the tables hold no switch for this name; a server that knows one takes it in WithExtraBody"
			}
		}
	}
	switch {
	case off != reasoning.OffOmit || reasoning.IsReasoningModel(route) || reasoning.OffByOmission(route):
	case toolsRule == reasoning.EffortToolsDisable:
		off = reasoning.OffEffortNone
	case bestEffort || !reasoning.PredatesThinking(route):
		unsent = "the tables list no thinking of this model; a server of one that thinks takes its switch in WithExtraBody"
		alwaysThinks = reasoning.PredatesThinking(route)
	}
	if bestEffort && !alwaysThinks {
		off, unsent = o.offOnAnUnknownServer(req, model, off, unsent)
	}
	reportOffNotSent(warn, model, unsent)
	o.writeOff(req, model, off, warn)
	return nil
}

var offFields = map[reasoning.OffWire]string{
	reasoning.OffDisableThinkingObject: thinkingField,
	reasoning.OffDisableDashScope:      enableThinkingField,
	reasoning.OffChatTemplate:          templateField,
	reasoning.OffEffortNone:            effortField,
}

// offOnAnUnknownServer covers a gateway that passes the call on to the vendor and a server that runs
// the weights: vLLM, Ollama and llama.cpp take the effort "none" and read no vendor's field, and
// Ollama, told by its port, by the tag after the name or by LiteLLM's prefix, reads no argument of a
// template either.
func (o *LLM) offOnAnUnknownServer(
	req *openaiclient.ChatRequest, model string, off reasoning.OffWire, unsent string,
) (reasoning.OffWire, string) {
	isOllama := o.servesOllama || strings.Contains(model, ":") || strings.HasPrefix(model, "ollama")
	field, takesEffort := offFields[off], !o.refuses(model, effortField)
	if unsent == "" && (off == reasoning.OffEffortNone && takesEffort || field == "" && !isOllama) {
		return off, ""
	}
	argument := reasoning.TemplateSwitchNamedBy(model)
	if argument != "" && !o.refuses(model, templateField) {
		req.ChatTemplateKwargs = map[string]any{argument: reasoning.ChatTemplateSwitchValue(argument, "disabled")}
	}
	if field != "" && !isOllama && !o.refuses(model, field) {
		return off, ""
	}
	if takesEffort {
		return reasoning.OffEffortNone, ""
	}
	if req.ChatTemplateKwargs != nil && !isOllama {
		return reasoning.OffOmit, ""
	}
	return reasoning.OffOmit, "the server refuses the fields that turn thinking off"
}

func (o *LLM) writeOff(req *openaiclient.ChatRequest, model string, off reasoning.OffWire, warn *llms.Warnings) {
	switch off { //nolint:exhaustive // only OpenAI-relevant wires are handled; others are a no-op
	case reasoning.OffEffortNone:
		o.writeDisableEffort(req)
		geminiKeepsThinking := !reasoning.OnOpenRouter(reasoning.RouteOn(model, o.host)) &&
			(reasoning.GeminiThinksAlways(model) || reasoning.GeminiUsesThinkingLevel(model))
		if geminiKeepsThinking || reasoning.ServedByMistral(model) && o.reachesMistral(model) {
			warn.AddOffFloor(model, "none")
		}
	case reasoning.OffDisableDashScope:
		thinkingOff := false
		req.EnableThinking = &thinkingOff
	case reasoning.OffDisableThinkingObject:
		req.Thinking = &openaiclient.ThinkingOptions{Type: "disabled"}
	case reasoning.OffChatTemplate:
		argument := reasoning.ChatTemplateOffSwitch(reasoning.RouteOn(model, o.host))
		req.ChatTemplateKwargs = map[string]any{argument: reasoning.ChatTemplateSwitchValue(argument, "disabled")}
	case reasoning.OffBetweenToolsClaude:
		req.Thinking = &openaiclient.ThinkingOptions{Type: "between_tools"}
		warn.AddOffFloor(model, req.Thinking.Type)
	}
}

func reportOffNotSent(warn *llms.Warnings, model, reason string) {
	if reason == "" {
		return
	}
	warn.Add(llms.Warning{Kind: llms.WarningDrop, Option: "WithReasoningDisabled", Model: model, Asked: "off", Reason: reason})
}

func (o *LLM) reachesMistral(model string) bool {
	if vendor := reasoning.ServedBy(model, o.host); vendor != reasoning.VendorUnknown {
		return vendor == reasoning.VendorMistral
	}
	return !reasoning.PublicProviderHost(o.host)
}

func (o *LLM) onOpenRouter(model string) bool {
	return reasoning.OnOpenRouter(reasoning.RouteOn(model, o.host))
}

func (o *LLM) carriesOff(model string, off reasoning.OffWire) bool {
	switch off { //nolint:exhaustive // the other wires go out on any host
	case reasoning.OffUnsupported:
		return false
	case reasoning.OffDisableThinkingObject:
		return !reasoning.ClaudeThinkingDefaultsOn(model) || o.sendsClaudeThinkingObject(model)
	case reasoning.OffBetweenToolsClaude:
		return o.host != anthropicAPIHost && o.sendsClaudeThinkingObject(model)
	}
	return true
}

func (o *LLM) writeDisableEffort(req *openaiclient.ChatRequest) {
	none := llms.ReasoningEffort(reasoning.OpenAIDisableEffort)
	if o.client.ModernReasoningFormat {
		req.Reasoning = &openaiclient.ReasoningOptions{Effort: none}
	} else {
		req.ReasoningEffort = &none
	}
}

func (o *LLM) applySamplingPolicy(
	req *openaiclient.ChatRequest, opts llms.CallOptions, thinks func() bool, warn *llms.Warnings,
) {
	model := o.effectiveModel(opts)
	before := takeSamplingSnapshot(req, opts)
	reason := samplingReason(model, o.host, thinks)
	o.enforceSamplingPolicy(req, opts, thinks)
	runsAtTemperature, runsAtTopP := 1.0, 1.0
	switch {
	case reasoning.IsClaude(model):
		runsAtTopP = reasoning.ClaudeDefaultTopP
	case reasoning.GeminiIgnoresSampling(reasoning.RouteOn(model, o.host)):
		runsAtTopP = 0.95
	case reasoning.FixesSampling(model, o.host):
		runsAtTopP = 0.95
		if before.temperature != nil {
			runsAtTemperature = reasoning.FixedTemperature(model, thinks())
		}
	}
	before.report(req, model, reason, runsAtTemperature, runsAtTopP, warn)

	limit, limited := o.samplingLimitOf(model, opts)
	if t := req.Temperature; t != nil {
		if limited && (*t < 0 || *t > limit.maxTemperature) {
			clampSampling(&req.Temperature, warn, "WithTemperature", model, min(max(*t, 0), limit.maxTemperature), limit.temperatureRule)
		} else {
			req.Temperature = warn.ClampClaudeTemperature(model, t)
		}
	}
	if p := req.TopP; p != nil && limited && (*p < limit.minTopP || *p > 1) {
		lowest := limit.minTopP
		if lowest == aboveZero {
			lowest = 0.01
		}
		clampSampling(&req.TopP, warn, "WithTopP", model, min(max(*p, lowest), 1), limit.topPRule)
	}
}

func clampSampling(field **float64, warn *llms.Warnings, option, model string, sent float64, reason string) {
	warn.Add(llms.Warning{
		Kind: llms.WarningClamp, Option: option, Model: model,
		Asked: strconv.FormatFloat(**field, 'g', -1, 64), Sent: strconv.FormatFloat(sent, 'g', -1, 64),
		Reason: reason,
	})
	*field = &sent
}

func (o *LLM) enforceSamplingPolicy(req *openaiclient.ChatRequest, opts llms.CallOptions, thinks func() bool) {
	model := o.effectiveModel(opts)
	if reasoning.RejectsMinP(model) {
		req.MinP = nil
	}
	if reasoning.ClaudeRejectsSampling(model) || reasoning.GeminiIgnoresSampling(reasoning.RouteOn(model, o.host)) {
		req.Temperature, req.TopP, req.TopK = nil, nil, nil
		return
	}
	if reasoning.FixesSampling(model, o.host) {
		req.Temperature, req.TopP = nil, nil
		req.FrequencyPenalty, req.PresencePenalty = nil, nil
		return
	}

	switch {
	case refusesSamplingWhileThinking(model, thinks):
		switch {
		case req.Temperature == nil:
		case reasoning.RejectsSamplingWhileThinking(model):
			req.Temperature = nil
		default:
			temperature := 1.0
			req.Temperature = &temperature
		}
		if req.Temperature != nil || req.TopP == nil ||
			!reasoning.ClaudeKeepsTopPWhileThinking(model, *req.TopP) {
			req.TopP = nil
		}
		req.TopK = nil
		req.FrequencyPenalty = nil
		req.PresencePenalty = nil
		req.LogProbs = false
		req.TopLogProbs = 0
	case reasoning.SamplesAsDeepSeek(model, o.host):
		takesTopP := reasoning.DeepSeekTakesTopPWhileThinking(model)
		if thinks() {
			req.Temperature = nil
			if !takesTopP {
				req.TopP = nil
			}
		} else if takesTopP {
			req.TopP = nil
		}
	case reasoning.ClaudeMutuallyExclusiveSampling(model) && req.Temperature != nil && req.TopP != nil:
		req.TopP = nil
	}
}

func refusesSamplingWhileThinking(model string, thinks func() bool) bool {
	return (reasoning.RejectsSamplingWhileThinking(model) || reasoning.ClaudeSupportsThinking(model)) && thinks()
}

func thinkingRunsWithoutTheExtraBody(model string, opts llms.CallOptions, wireEffort string) bool {
	if opts.Reasoning.IsDisabled() {
		return false
	}
	if isThinkingOnTheWire(wireEffort) || reasoning.ThinkingMarkedInName(model) {
		return true
	}
	if wireEffort == reasoning.OpenAIDisableEffort {
		return false
	}
	if reasoning.ClaudeSupportsThinking(model) {
		return reasoning.ClaudeThinkingDefaultsOn(model)
	}
	return !reasoning.ThinkingOptIn(model)
}

func isThinkingOnTheWire(wireEffort string) bool {
	return wireEffort != "" && wireEffort != reasoning.OpenAIDisableEffort
}

// addToolsToRequest adds tools to the request from functions and tool definitions.
func (o *LLM) addToolsToRequest(
	req *openaiclient.ChatRequest, opts llms.CallOptions, warn *llms.Warnings, responses bool,
) error {
	if offered := len(opts.Tools) + len(opts.Functions) + llms.ExtraBodyTools(llms.ExtraBody(opts)); offered > 0 && !responses {
		model := o.effectiveModel(opts)
		if o.servesResponses && reasoning.ChatRefusesTools(model, o.apiHost(), o.toolTurnMode(model, opts)) {
			refusal := &reasoning.ErrChatToolsUnsupported{Model: model}
			if asked := strconv.Itoa(offered); warn.KeepRefusal(model, "WithTools", asked, asked, refusal) {
				return refusal
			}
		}
	}

	// add function-based tools (deprecated approach)
	for _, fn := range opts.Functions {
		req.Tools = append(req.Tools, openaiclient.Tool{
			Type: "function",
			Function: openaiclient.FunctionDefinition{
				Name:        fn.Name,
				Description: fn.Description,
				Parameters:  functionParameters(fn.Parameters, fn.Strict),
				Strict:      fn.Strict,
			},
		})
	}

	if responses && len(opts.Functions)+len(opts.Tools) > 0 && opts.FunctionCallBehavior != "" && req.ToolChoice == nil {
		req.ToolChoice = toolChoiceOf(opts.FunctionCallBehavior)
	}

	// if opts.Tools is not empty, append them to req.Tools
	for _, tool := range opts.Tools {
		t, err := toolFromTool(tool)
		if err != nil {
			return fmt.Errorf("failed to convert llms tool to openai tool: %w", err)
		}
		req.Tools = append(req.Tools, t)
	}

	return nil
}

func toolsOnTheWire(req *openaiclient.ChatRequest) bool {
	return len(req.Tools) > 0 || llms.ExtraBodyTools(req.ExtraBody) > 0
}

// miniMaxInvoke opens a tool call in the chat template of MiniMax-M3, whose token stands before every tag.
const miniMaxInvoke = "]<]minimax[>[<invoke name="

func callLeftInTheText(choice *llms.ContentChoice) bool {
	return len(choice.ToolCalls) == 0 && !choice.Truncated && strings.Contains(choice.Content, miniMaxInvoke)
}

func refusalFrom(result *openaiclient.ChatCompletionResponse) (*llms.ErrModelRefusal, int) {
	for i, c := range result.Choices {
		if c.Message.Refusal == "" {
			continue
		}
		read, written := result.Usage.CachedInputTokens(), result.Usage.CacheWriteInputTokens()
		return &llms.ErrModelRefusal{
			Provider:                 "openai",
			Message:                  c.Message.Refusal,
			InputTokens:              result.Usage.PromptTokens - read - written,
			OutputTokens:             completionTokens(&result.Usage),
			CacheCreationInputTokens: written,
			CacheReadInputTokens:     read,
		}, i
	}
	return nil, 0
}

func (o *LLM) partialWithTruncation(
	result *openaiclient.ChatCompletionResponse, warn *llms.Warnings, opts llms.CallOptions, cause error,
) (*llms.ContentResponse, error) {
	if result.Usage.PromptTokens+result.Usage.CompletionTokens == 0 && !result.UsageLost {
		warn.AddUsageLost(o.effectiveModel(opts), "the stream ended before its token counts")
	}
	partial := o.processResponse(result, warn, o.effectiveModel(opts))
	if truncated := llms.CheckTruncation(partial, opts); truncated != nil {
		return partial, errors.Join(cause, truncated)
	}

	return partial, cause
}

func (o *LLM) processResponse(
	result *openaiclient.ChatCompletionResponse, warn *llms.Warnings, model string,
) *llms.ContentResponse {
	if result.UsageLost {
		warn.AddUsageLost(model, "the stream ended after every choice finished and before its usage chunk")
	}
	choices := make([]*llms.ContentChoice, len(result.Choices))

	for i, c := range result.Choices {
		stopReason := string(c.FinishReason)
		thoughts := c.Reasoning
		if thoughts == nil {
			thoughts = cmp.Or(
				reasoningFromItems(c.Message.ReasoningItems, c.Message.ReasoningContent),
				o.processReasoning(c.Message.ReasoningContent, c.Message.ThinkingBlocks),
			)
		}
		for _, part := range c.Parts {
			if text, ok := part.(llms.TextContent); ok {
				text.Reasoning.WrittenBy(model)
			}
		}
		choices[i] = &llms.ContentChoice{
			Content:        c.Message.Content,
			Reasoning:      thoughts.WrittenBy(model),
			StopReason:     stopReason,
			Truncated:      llms.IsTruncated(stopReason),
			GenerationInfo: o.processUsage(&result.Usage),
			Parts:          c.Parts,
		}

		// Surface a Structured Outputs refusal so callers can tell it apart from a
		// schema-valid answer without treating it as a validation failure.
		if c.Message.Refusal != "" {
			choices[i].GenerationInfo["Refusal"] = c.Message.Refusal
		}

		o.processToolCalls(choices[i], c)
	}

	return &llms.ContentResponse{Choices: choices, Warnings: warn.List()}
}

func completionTokens(usage *openaiclient.ChatUsage) int {
	if thoughts := usage.CompletionTokensDetails.ReasoningTokens; thoughts > 0 &&
		usage.TotalTokens == usage.PromptTokens+usage.CompletionTokens+thoughts {
		return usage.CompletionTokens + thoughts
	}
	return usage.CompletionTokens
}

func (o *LLM) processUsage(usage *openaiclient.ChatUsage) map[string]any {
	info := map[string]any{
		"CompletionTokens":  completionTokens(usage),
		"PromptTokens":      usage.PromptTokens,
		"TotalTokens":       usage.TotalTokens,
		"ReasoningTokens":   usage.CompletionTokensDetails.ReasoningTokens,
		"PromptAudioTokens": usage.PromptTokensDetails.AudioTokens,
		// Standardized fields for cross-provider compatibility
		"PromptCachedTokens":                 usage.CachedInputTokens(),
		"CacheReadInputTokens":               usage.CachedInputTokens(),
		"CacheCreationInputTokens":           usage.CacheWriteInputTokens(),
		"CompletionAudioTokens":              usage.CompletionTokensDetails.AudioTokens,
		"CompletionReasoningTokens":          usage.CompletionTokensDetails.ReasoningTokens,
		"CompletionAcceptedPredictionTokens": usage.CompletionTokensDetails.AcceptedPredictionTokens,
		"CompletionRejectedPredictionTokens": usage.CompletionTokensDetails.RejectedPredictionTokens,
	}
	// Special fields for OpenRouter provider
	for key, cost := range map[string]*float64{
		"UpstreamInferencePromptCost":      usage.CostDetails.UpstreamInferencePromptCost,
		"UpstreamInferenceCompletionsCost": usage.CostDetails.UpstreamInferenceCompletionsCost,
	} {
		if cost != nil {
			info[key] = *cost
		}
	}

	return info
}

// processReasoning processes reasoning content in the response.
func (o *LLM) sendsThinkingBlocks(model string) bool {
	return o.client != nil && o.client.ThinkingBlocks &&
		reasoning.ClaudeSupportsThinking(model) && o.sendsClaudeThinkingObject(model)
}

func (o *LLM) processReasoning(reasoningContent string, blocks []openaiclient.ThinkingBlock) *reasoning.ContentReasoning {
	if o.client == nil || !o.client.ThinkingBlocks {
		blocks = nil
	}
	var thoughts reasoning.Collector
	for _, block := range blocks {
		if block.Type == "redacted_thinking" {
			thoughts.Encrypted([]byte(block.Data))
			continue
		}
		thoughts.Thought(block.Thinking, []byte(block.Signature))
	}
	if signed := thoughts.Reasoning(); !signed.IsEmpty() {
		return signed
	}
	if reasoningContent == "" {
		return nil
	}

	return &reasoning.ContentReasoning{
		Content:   reasoningContent,
		Signature: nil, // not supported yet for OpenAI compatible providers
	}
}

// processToolCalls processes tool calls in the response.
func (o *LLM) processToolCalls(choice *llms.ContentChoice, c *openaiclient.ChatCompletionChoice) {
	// legacy function call handling
	if c.FinishReason == "function_call" && c.Message.FunctionCall != nil {
		choice.FuncCall = &llms.FunctionCall{
			Name:      c.Message.FunctionCall.Name,
			Arguments: c.Message.FunctionCall.Arguments,
		}
	}

	for _, tool := range c.Message.ToolCalls {
		choice.ToolCalls = append(choice.ToolCalls, llms.ToolCall{
			ID:   cmp.Or(tool.ID, toolcall.NewID()),
			Type: string(tool.Type),
			FunctionCall: &llms.FunctionCall{
				Name:      tool.Function.Name,
				Arguments: tool.Function.Arguments,
			},
		})
	}

	// populate legacy single-function call field for backwards compatibility
	if len(choice.ToolCalls) > 0 {
		choice.FuncCall = choice.ToolCalls[0].FunctionCall
	}
}

func normalizeArguments(response *llms.ContentResponse) {
	normalize := func(call *llms.FunctionCall) {
		if call != nil {
			call.Arguments = toolcall.Normalize(call.Arguments)
		}
	}
	for _, choice := range response.Choices {
		if choice.Truncated || choice.StopReason == string(openaiclient.FinishReasonContentFilter) {
			continue
		}
		normalize(choice.FuncCall)
		for _, call := range choice.ToolCalls {
			normalize(call.FunctionCall)
		}
		for _, part := range choice.Parts {
			if call, ok := part.(llms.ToolCall); ok {
				normalize(call.FunctionCall)
			}
		}
	}
}

// CreateEmbedding creates embeddings for the given input texts.
func (o *LLM) CreateEmbedding(ctx context.Context, inputTexts []string) ([][]float32, error) {
	embeddings, err := o.client.CreateEmbedding(ctx, &openaiclient.EmbeddingRequest{
		Input: inputTexts,
		Model: o.client.EmbeddingModel,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to create openai embeddings: %w", err)
	}
	if len(embeddings) == 0 {
		return nil, ErrEmptyResponse
	}
	if len(inputTexts) != len(embeddings) {
		return nil, ErrUnexpectedResponseLength
	}
	return embeddings, nil
}

// ExtractToolParts extracts the tool parts from a message.
func ExtractToolParts(msg *ChatMessage) ([]llms.ContentPart, []llms.ToolCall, []llms.ToolCallResponse) {
	var content []llms.ContentPart
	var toolCalls []llms.ToolCall
	var toolCallResponses []llms.ToolCallResponse
	for _, part := range msg.MultiContent {
		switch p := part.(type) {
		case llms.ToolCall:
			toolCalls = append(toolCalls, p)
		case llms.ToolCallResponse:
			toolCallResponses = append(toolCallResponses, p)
		case llms.TextContent:
			if p.Text == "" {
				continue
			}
			content = append(content, p)
		case llms.ImageURLContent, llms.BinaryContent:
			content = append(content, p)
		default:
			// ignore other parts
		}
	}
	return content, toolCalls, toolCallResponses
}

func binaryAsImageURLs(parts []llms.ContentPart) ([]llms.ContentPart, error) {
	for i, part := range parts {
		binary, ok := part.(llms.BinaryContent)
		if !ok {
			continue
		}
		if !strings.HasPrefix(strings.ToLower(binary.MIMEType), "image/") {
			return nil, fmt.Errorf("%w: binary content of type %q", ErrUnsupportedContentType, binary.MIMEType)
		}
		parts[i] = llms.ImageURLContent{URL: binary.String()}
	}
	return parts, nil
}

func signedThinkingBlocks(parts []llms.ContentPart, claude string) []openaiclient.ThinkingBlock {
	var blocks []openaiclient.ThinkingBlock
	for _, part := range parts {
		text, ok := part.(llms.TextContent)
		if !ok {
			continue
		}
		for _, block := range reasoning.ForClaude(text.Reasoning, claude).Sequence() {
			switch {
			case block.Redacted != nil:
				blocks = append(blocks, openaiclient.ThinkingBlock{Type: "redacted_thinking", Data: string(block.Redacted)})
			case len(block.Signature) > 0:
				blocks = append(blocks, openaiclient.ThinkingBlock{
					Type: "thinking", Thinking: block.Text, Signature: string(block.Signature),
				})
			}
		}
	}
	return blocks
}

func encryptedReasoningItems(parts []llms.ContentPart) []openaiclient.ResponsesReasoningItem {
	var items []openaiclient.ResponsesReasoningItem
	for _, part := range parts {
		text, ok := part.(llms.TextContent)
		if !ok {
			continue
		}
		for _, block := range text.Reasoning.Sequence() {
			if block.ID != "" && len(block.Redacted) > 0 {
				items = append(items, reasoningItem(block))
			}
		}
	}
	return items
}

func reasoningFromItems(items []openaiclient.ResponsesReasoningItem, content string) *reasoning.ContentReasoning {
	blocks := make([]reasoning.Block, 0, len(items))
	summarized := false
	for _, item := range items {
		if item.ID == "" || item.EncryptedContent == "" {
			continue
		}
		block := reasoning.Block{ID: item.ID, Text: item.Text(), Redacted: []byte(item.EncryptedContent)}
		summarized = summarized || block.Text != ""
		blocks = append(blocks, block)
	}
	if len(blocks) > 0 && !summarized {
		blocks[0].Text = content
	}
	return reasoning.FromBlocks(blocks)
}

// extractReasoningContent returns the first readable reasoning of a turn; Gemini
// keeps it on the tool call, the other vendors on the text.
func extractReasoningContent(parts []llms.ContentPart) string {
	for _, part := range parts {
		var thought *reasoning.ContentReasoning
		switch p := part.(type) {
		case llms.TextContent:
			thought = p.Reasoning
		case llms.ToolCall:
			thought = p.Reasoning
		}
		if thought != nil && thought.Content != "" {
			return thought.Content
		}
	}
	return ""
}

func withThinkTags(parts []llms.ContentPart, thought string) []llms.ContentPart {
	if thought == "" {
		return parts
	}
	head := "<think>" + thought + "</think>"
	if len(parts) > 0 {
		if text, ok := parts[0].(llms.TextContent); ok {
			if strings.HasPrefix(text.Text, "<think>") {
				return parts
			}
			text.Text = head + text.Text
			parts[0] = text
			return parts
		}
	}
	return slices.Insert(parts, 0, llms.ContentPart(llms.TextContent{Text: head}))
}

// toolFromTool converts an llms.Tool to a Tool.
func toolFromTool(t llms.Tool) (openaiclient.Tool, error) {
	tool := openaiclient.Tool{
		Type: openaiclient.ToolType(t.Type),
	}
	switch t.Type {
	case string(openaiclient.ToolTypeFunction):
		tool.Function = openaiclient.FunctionDefinition{
			Name:        t.Function.Name,
			Description: t.Function.Description,
			Parameters:  functionParameters(t.Function.Parameters, t.Function.Strict),
			Strict:      t.Function.Strict,
		}
	default:
		return openaiclient.Tool{}, fmt.Errorf("tool type %v not supported", t.Type)
	}
	return tool, nil
}

func functionParameters(parameters any, strict bool) any {
	if strict && toolcall.NoParameters(parameters) {
		return map[string]any{
			"type": "object", "properties": map[string]any{}, "additionalProperties": false, "required": []string{},
		}
	}
	return toolcall.Schema(parameters)
}

// toolCallsFromToolCalls converts a slice of llms.ToolCall to a slice of ToolCall.
func toolCallsFromToolCalls(tcs []llms.ToolCall) []openaiclient.ToolCall {
	toolCalls := make([]openaiclient.ToolCall, len(tcs))
	for idx, tc := range tcs {
		toolCalls[idx] = toolCallFromToolCall(tc)
	}
	return toolCalls
}

// toolCallFromToolCall converts an llms.ToolCall to a ToolCall.
func toolCallFromToolCall(tc llms.ToolCall) openaiclient.ToolCall {
	toolType := openaiclient.ToolType(tc.Type)
	if toolType == "" {
		toolType = openaiclient.ToolTypeFunction
	}
	return openaiclient.ToolCall{
		ID:   tc.ID,
		Type: toolType,
		Function: openaiclient.ToolFunction{
			Name:      tc.FunctionCall.Name,
			Arguments: toolcall.Normalize(tc.FunctionCall.Arguments),
		},
	}
}

// webSearchOptionsFromCallOptions converts llms.WebSearchOptions to openaiclient.WebSearchOptions.
func webSearchOptionsFromCallOptions(opts *llms.WebSearchOptions) *openaiclient.WebSearchOptions {
	if opts == nil {
		return nil
	}
	result := &openaiclient.WebSearchOptions{
		SearchContextSize: opts.SearchContextSize,
	}
	if opts.UserLocation != nil {
		result.UserLocation = &openaiclient.UserLocation{
			Type: opts.UserLocation.Type,
		}
		if opts.UserLocation.Approximate != nil {
			result.UserLocation.Approximate = &openaiclient.ApproximateLocation{
				Country: opts.UserLocation.Approximate.Country,
				City:    opts.UserLocation.Approximate.City,
				Region:  opts.UserLocation.Approximate.Region,
			}
		}
	}
	return result
}

func toolChoiceForTheToolsOffered(opts llms.CallOptions, model string, warn *llms.Warnings) any {
	if !llms.OffersTools(opts) {
		warn.AddToolChoiceWithoutTools(model, opts.ToolChoice)
		return nil
	}
	return openaiToolChoice(opts.ToolChoice)
}

func toolChoiceOf(behavior llms.FunctionCallBehavior) any {
	var function llms.FunctionReference
	if json.Unmarshal([]byte(behavior), &function) == nil && function.Name != "" {
		return llms.ToolChoice{Type: "function", Function: &function}
	}
	return string(behavior)
}

func openaiToolChoice(choice any) any {
	switch kind, name := llms.ClassifyToolChoice(choice); kind {
	case llms.ToolChoiceNamed:
		return llms.ToolChoice{Type: "function", Function: &llms.FunctionReference{Name: name}}
	case llms.ToolChoiceAny:
		return "required"
	case llms.ToolChoiceAuto:
		return "auto"
	case llms.ToolChoiceNone:
		return "none"
	default:
		return choice
	}
}

func derefInt(i *int) int {
	if i == nil {
		return 0
	}
	return *i
}
