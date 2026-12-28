package openai

import (
	"cmp"
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

const (
	azureV1       = "https://unit.openai.azure.com/openai/v1"
	azureResource = "https://unit.openai.azure.com"
)

func azureDeployment(kind APIType) []Option {
	return []Option{WithBaseURL(azureResource), WithAPIType(kind), WithAPIVersion("2025-04-01-preview")}
}

type doorCall struct {
	path string
	raw  string
	body map[string]any
	resp *llms.ContentResponse
	err  error
}

func callOver(t *testing.T, client []Option, messages []llms.MessageContent, opts ...llms.CallOption) doorCall {
	t.Helper()

	doer := &bodyDoer{}
	client = append([]Option{WithHTTPClient(doer)}, client...)
	resp, err := newUnitLLM(t, client...).GenerateContent(context.Background(), messages, opts...)
	call := doorCall{path: doer.path, raw: string(doer.body), resp: resp, err: err}
	if doer.body != nil {
		require.NoError(t, json.Unmarshal(doer.body, &call.body))
	}
	return call
}

func callNamingItsModel(
	t *testing.T, model string, client []Option, messages []llms.MessageContent, opts ...llms.CallOption,
) doorCall {
	t.Helper()

	return callOver(t, append([]Option{WithModel("gpt-6-luna")}, client...), messages, append(opts, llms.WithModel(model))...)
}

func (c doorCall) outcome() string {
	api, effort := "chat", c.body["reasoning_effort"]
	if strings.HasSuffix(c.path, "/responses") {
		nested, _ := c.body["reasoning"].(map[string]any)
		api, effort = "responses", nested["effort"]
	}
	switch {
	case c.body == nil:
		return "refused"
	case effort == nil:
		return api
	}
	return api + ":" + effort.(string)
}

var azureLevels = []llms.ReasoningEffort{"", "off", "minimal", "low", "medium", "high", "xhigh", "max"}

// azureCalls holds what Microsoft documents on azure/foundry/openai/how-to/reasoning: "Tool calling
// with reasoning models" for the calls with tools, "API and feature support" for the levels of a
// model and for the models without Chat Completions. Its columns are azureLevels; a cell is the API
// that takes the call and the level on the wire. deployment is the same call at a deployment URL,
// where there is only Chat Completions; an empty one repeats v1. GPT-6.4 Sol, which the page does not
// list, follows GPT-6.2 Sol and is refused nothing for it.
var azureCalls = []struct {
	models         string
	tools          []bool
	v1, deployment string
}{
	{
		"gpt-5.6-sol gpt-5.6-terra gpt-5.6-luna gpt-6-sol gpt-6-luna gpt-6.1-terra", []bool{false},
		"chat chat:none chat:low chat:low chat:medium chat:high chat:xhigh responses:max",
		"chat chat:none chat:low chat:low chat:medium chat:high chat:xhigh chat:xhigh",
	},
	{
		"gpt-5.6-sol gpt-5.6-terra gpt-5.6-luna gpt-6-sol gpt-6-luna", []bool{true},
		"chat:none chat:none responses:low responses:low responses:medium responses:high responses:xhigh responses:max",
		"chat:none chat:none refused refused refused refused refused refused",
	},
	{
		"gpt-6.1-terra", []bool{true},
		"responses chat:none responses:low responses:low responses:medium responses:high responses:xhigh responses:max",
		"chat chat:none chat:low chat:low chat:medium chat:high chat:xhigh chat:xhigh",
	},
	{
		"gpt-6-astra gpt-6.1-sol gpt-6.2-astra gpt-6.2-sol gpt-6.3-astra", []bool{false},
		"chat refused chat:low chat:low chat:medium chat:high chat:xhigh responses:max",
		"chat refused chat:low chat:low chat:medium chat:high chat:xhigh chat:xhigh",
	},
	{
		"gpt-6-astra gpt-6.1-sol gpt-6.2-astra gpt-6.2-sol gpt-6.3-astra", []bool{true},
		"responses refused responses:low responses:low responses:medium responses:high responses:xhigh responses:max",
		"chat refused chat:low chat:low chat:medium chat:high chat:xhigh chat:xhigh",
	},
	{
		"gpt-6.4-sol", []bool{false},
		"chat chat:none chat:low chat:low chat:medium chat:high chat:xhigh responses:max",
		"chat chat:none chat:low chat:low chat:medium chat:high chat:xhigh chat:xhigh",
	},
	{
		"gpt-6.4-sol", []bool{true},
		"responses responses:none responses:low responses:low responses:medium responses:high responses:xhigh responses:max",
		"chat chat:none chat:low chat:low chat:medium chat:high chat:xhigh chat:xhigh",
	},
	{
		"gpt-5.4 gpt-5.4-mini gpt-5.4-nano gpt-5.5", []bool{false},
		"chat chat:none chat:low chat:low chat:medium chat:high chat:xhigh chat:xhigh", "",
	},
	{
		"gpt-5.4 gpt-5.4-mini gpt-5.4-nano gpt-5.5", []bool{true},
		"chat chat:none responses:low responses:low responses:medium responses:high responses:xhigh responses:xhigh",
		"chat chat:none refused refused refused refused refused refused",
	},
	{
		"gpt-5.4-pro", []bool{false},
		"responses refused responses:medium responses:medium responses:medium responses:high responses:xhigh responses:xhigh",
		"chat refused chat:medium chat:medium chat:medium chat:high chat:xhigh chat:xhigh",
	},
	{
		"gpt-5.4-pro", []bool{true},
		"responses refused responses:medium responses:medium responses:medium responses:high responses:xhigh responses:xhigh",
		"chat refused refused refused refused refused refused refused",
	},
	{
		"gpt-5.1-codex gpt-5.1-codex-mini", []bool{false, true},
		"responses responses:none responses:low responses:low responses:medium responses:high responses:high responses:high",
		"chat chat:none chat:low chat:low chat:medium chat:high chat:high chat:high",
	},
	{"gpt-5.2", []bool{false, true}, "chat chat:none chat:low chat:low chat:medium chat:high chat:xhigh chat:xhigh", ""},
	{"gpt-5.1", []bool{false, true}, "chat chat:none chat:low chat:low chat:medium chat:high chat:high chat:high", ""},
	{"gpt-5 gpt-5-mini", []bool{false, true}, "chat refused chat:minimal chat:low chat:medium chat:high chat:high chat:high", ""},
	{"o3 o4-mini grok-4.5", []bool{false, true}, "chat refused chat:low chat:low chat:medium chat:high chat:high chat:high", ""},
	{"gpt-4.1 gpt-4.1-mini gpt-4o", []bool{false, true}, "chat chat chat chat chat chat chat chat", ""},
	{
		"DeepSeek-V4.1-Flash Llama-4-Maverick my-deployment prod-gpt-6-sol", []bool{false, true},
		"chat chat chat:minimal chat:low chat:medium chat:high chat:xhigh chat:max", "",
	},
}

func azureAsk(level llms.ReasoningEffort, tools, streamed bool) (reasoning.ThinkingMode, []llms.CallOption) {
	mode, opts := reasoning.ThinkingBudget, []llms.CallOption{
		llms.WithTemperature(0.3), llms.WithPromptCacheKey("flow-7"), llms.WithCacheLayout(llms.CacheLayoutNone),
	}
	switch level {
	case "":
		mode = reasoning.ThinkingDefault
	case "off":
		mode, opts = reasoning.ThinkingOff, append(opts, llms.WithReasoningDisabled())
	default:
		opts = append(opts, llms.WithReasoning(level, 0))
	}
	if tools {
		opts = append(opts, llms.WithTools([]llms.Tool{weatherTool()}))
	}
	if streamed {
		opts = append(opts, llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))
	}
	return mode, opts
}

type azureDoor struct {
	name, path string
	client     []Option
}

func azureDoors(cell int) []azureDoor {
	inTurn := []azureDoor{
		{"deployment, Entra", "", azureDeployment(APITypeAzureAD)},
		{"v1, Foundry project", "/api/projects/web/openai/v1", []Option{
			WithBaseURL("https://unit.services.ai.azure.com/api/projects/web/openai/v1/"),
		}},
		{"v1, Cognitive", "/openai/v1", []Option{WithBaseURL("https://unit.cognitiveservices.azure.com/openai/v1")}},
	}
	return []azureDoor{
		{"deployment", "", azureDeployment(APITypeAzure)},
		{"v1", "/openai/v1", []Option{WithBaseURL(azureV1)}},
		{"v1, Foundry", "/openai/v1", []Option{WithBaseURL("https://unit.services.ai.azure.com/openai/v1")}},
		inTurn[cell%len(inTurn)],
	}
}

func TestAzureSendsToResponsesOnlyWhatItsChatCompletionsRefuses(t *testing.T) {
	t.Parallel()

	human := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}
	cell := 0
	for _, row := range azureCalls {
		v1, deployment := strings.Fields(row.v1), strings.Fields(cmp.Or(row.deployment, row.v1))
		for i, level := range azureLevels {
			for _, model := range strings.Fields(row.models) {
				for _, tools := range row.tools {
					for _, streamed := range []bool{false, true} {
						mode, opts := azureAsk(level, tools, streamed)
						cell++
						atDeployment := ""
						for _, at := range azureDoors(cell) {
							what := []any{"%s, %s asked for %q, tools %t, streamed %t", at.name, model, level, tools, streamed}
							isV1, want, path := at.path != "", deployment[i], "/openai/deployments/"+model
							if isV1 {
								want, path = v1[i], at.path
							}
							call := callOver(t, append([]Option{WithModel(model), WithDaybreak(DaybreakRed)}, at.client...), human, opts...)
							require.Equal(t, want, call.outcome(), what...)
							for _, field := range []string{"include", "prompt_cache_key", "prompt_cache_options", "access_programs"} {
								require.NotContains(t, call.body, field, what...)
							}

							onResponses := strings.HasPrefix(want, "responses")
							replay := reasoning.ReplayPolicy(reasoning.ReplayTarget{
								Model: model, Host: "unit.openai.azure.com", API: reasoning.ReplayChat,
								Tools: tools, Mode: mode, Effort: string(level), ChatOnly: !isV1,
							})
							require.Equal(t, onResponses && level != "off", replay.Needs == reasoning.PastReasoningOwnTurns, what...)

							switch {
							case want == "refused" && level == "off":
								require.ErrorAs(t, call.err, new(*reasoning.ErrReasoningOffUnsupported), what...)
							case want == "refused":
								require.ErrorAs(t, call.err, new(*reasoning.ErrEffortWithTools), what...)
							case onResponses:
								require.NoError(t, call.err, what...)
								require.Equal(t, path+"/responses", call.path, what...)
								require.Equal(t, false, call.body["store"], what...)
							default:
								require.Equal(t, path+"/chat/completions", call.path, what...)
								atDeployment = cmp.Or(atDeployment, call.raw)
								require.Equal(t, atDeployment, call.raw, what...)
							}
						}
					}
				}
			}
		}
	}
}

func TestServesResponsesIsWhereALevelBesideToolsGoesToResponses(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		baseURL string
		kind    APIType
		path    string
	}{
		{"", APITypeOpenAI, "/v1/responses"},
		{"https://api.openai.com/v1", APITypeOpenAI, "/v1/responses"},
		{"https://gw.internal/litellm/openai_passthrough/v1", APITypeOpenAI, "/litellm/openai_passthrough/v1/responses"},
		{azureV1, APITypeOpenAI, "/openai/v1/responses"},
		{azureV1 + "/", APITypeOpenAI, "/openai/v1/responses"},
		{"https://unit.openai.azure.com:443/openai/v1", APITypeOpenAI, "/openai/v1/responses"},
		{"https://Unit.OpenAI.Azure.com/openai/v1", APITypeOpenAI, "/openai/v1/responses"},
		{"https://unit.services.ai.azure.com/openai/v1", APITypeOpenAI, "/openai/v1/responses"},
		{"https://unit.services.ai.azure.com/api/projects/web/openai/v1", APITypeOpenAI, "/api/projects/web/openai/v1/responses"},
		{"https://unit.cognitiveservices.azure.com/openai/v1", APITypeOpenAI, "/openai/v1/responses"},

		{azureResource, APITypeAzure, ""},
		{azureResource, APITypeAzureAD, ""},
		{azureV1, APITypeAzure, ""},
		{azureV1, APITypeAzureAD, ""},
		{"https://gw.internal/openai_passthrough", APITypeAzureAD, ""},
		{azureResource, APITypeOpenAI, ""},
		{azureResource + "/openai/deployments/x", APITypeOpenAI, ""},
		{"https://unit.services.ai.azure.com/models", APITypeOpenAI, ""},
		{"https://unit.openai.azure.us/openai/v1", APITypeOpenAI, ""},
		{"https://unit.openai.azure.com.example.org/openai/v1", APITypeOpenAI, ""},
		{"https://apim.azure-api.net/openai/v1", APITypeOpenAI, ""},
		{"https://gw.internal/openai/v1", APITypeOpenAI, ""},
		{"https://openrouter.ai/api/v1", APITypeOpenAI, ""},
	} {
		require.Equal(t, tc.path != "", ServesResponses(tc.baseURL, tc.kind), "%s as %s", tc.baseURL, tc.kind)

		client := []Option{WithBaseURL(tc.baseURL), WithAPIType(tc.kind), WithAPIVersion("2025-04-01-preview"), WithModel("gpt-6.1-sol")}
		call := callOver(t, client, []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
			llms.WithTools([]llms.Tool{weatherTool()}), llms.WithReasoning(llms.ReasoningHigh, 0))
		if tc.path != "" {
			require.Equal(t, tc.path, call.path, "%s as %s", tc.baseURL, tc.kind)
		} else {
			require.True(t, strings.HasSuffix(call.path, "/chat/completions"), "%s as %s sent the tool turn to %s", tc.baseURL, tc.kind, call.path)
		}
	}
}

func TestAStopWordKeepsAMaxCallOnChatCompletionsOnAzureAlone(t *testing.T) {
	t.Parallel()

	human := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}
	stop := llms.WithStopWords([]string{"END"})
	call := callOver(t, []Option{WithBaseURL(azureV1), WithModel("gpt-6.2-sol")}, human, stop, llms.WithReasoning(llms.ReasoningMax, 0))
	require.NoError(t, call.err)
	require.Equal(t, "chat:xhigh", call.outcome())
	require.Equal(t, []any{"END"}, call.body["stop"])
	require.Equal(t, llms.WarningClamp, warningFor(t, call.resp, "WithReasoning").Kind)

	call = callOver(t, []Option{WithBaseURL(azureV1), WithModel("gpt-6.2-sol")}, human, stop, llms.WithTools([]llms.Tool{weatherTool()}))
	require.ErrorAs(t, call.err, new(*reasoning.ErrStopWordsUnsupported))
	require.Nil(t, call.body)

	call = callOver(t, []Option{WithModel("gpt-6.4-sol")}, human, stop, llms.WithReasoning(llms.ReasoningMax, 0))
	require.NoError(t, call.err)
	require.Equal(t, "responses:max", call.outcome(), "a release OpenAI's tables do not list is refused nothing")
	require.NotContains(t, call.body, "stop")
	require.Equal(t, llms.WarningInherit, warningFor(t, call.resp, "WithStopWords").Kind)
}

func TestToolsInTheExtraBodyGoOutOnlyWhereChatCompletionsTakesThem(t *testing.T) {
	t.Parallel()

	const openAI = "https://api.openai.com/v1"
	high, off := llms.WithReasoning(llms.ReasoningHigh, 0), llms.WithReasoningDisabled()
	highest := llms.WithReasoning(llms.ReasoningMax, 0)
	for _, tc := range []struct {
		baseURL, model string
		opts           []llms.CallOption
		want           string
		refusal        any
	}{
		{azureV1, "gpt-5.6-terra", nil, "chat:none", nil},
		{azureV1, "gpt-5.6-terra", []llms.CallOption{high}, "refused", new(*reasoning.ErrEffortWithTools)},
		{azureV1, "gpt-5.6-terra", []llms.CallOption{highest}, "refused", new(*reasoning.ErrEffortWithTools)},
		{azureV1, "gpt-6.1-terra", []llms.CallOption{off}, "chat:none", nil},
		{azureV1, "gpt-6.1-terra", nil, "refused", new(*reasoning.ErrChatToolsUnsupported)},
		{azureV1, "gpt-6.1-terra", []llms.CallOption{high}, "refused", new(*reasoning.ErrChatToolsUnsupported)},
		{azureV1, "gpt-6.3-astra", nil, "refused", new(*reasoning.ErrChatToolsUnsupported)},
		{azureV1, "gpt-5.2", []llms.CallOption{high}, "chat:high", nil},
		{openAI, "gpt-6.2-sol", nil, "refused", new(*reasoning.ErrChatToolsUnsupported)},
	} {
		call := callNamingItsModel(t, tc.model, []Option{WithBaseURL(tc.baseURL)},
			[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, append(tc.opts, weatherToolInTheExtraBody())...)
		assert.Equal(t, tc.want, call.outcome(), "%s on %s, %d options", tc.model, tc.baseURL, len(tc.opts))
		if tc.refusal != nil {
			assert.ErrorAs(t, call.err, tc.refusal, tc.model)
		}
	}
}

func TestAzureGetsTheSamplingAsAsked(t *testing.T) {
	t.Parallel()

	for model, want := range map[string]string{"gpt-5.1-codex": "responses:none", "gpt-6-luna": "chat:none"} {
		call := callOver(t, []Option{WithBaseURL(azureV1), WithModel(model)}, []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
			llms.WithReasoningDisabled(), llms.WithTemperature(2.5), llms.WithTopP(1.5))
		require.Equal(t, want, call.outcome(), model)
		require.InDelta(t, 2.5, call.body["temperature"], 0, model)
		require.InDelta(t, 1.5, call.body["top_p"], 0, model)
		require.Empty(t, call.resp.Warnings, model)
	}
}

func TestAnAccessProgramOfTheExtraBodyIsNoFieldOfAzuresResponses(t *testing.T) {
	t.Parallel()

	extra := llms.WithExtraBody(map[string]any{"access_programs": map[string]any{"cyber": "daybreak_blue"}, "service_tier": "flex"})
	human := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}
	call := callOver(t, []Option{WithBaseURL(azureV1), WithModel("gpt-6.2-sol")}, human, extra, llms.WithTools([]llms.Tool{weatherTool()}))
	require.NoError(t, call.err)
	require.Equal(t, "responses", call.outcome())
	require.NotContains(t, call.body, "access_programs")
	require.Equal(t, "flex", call.body["service_tier"])
	w := warningFor(t, call.resp, "WithExtraBody")
	require.Equal(t, llms.WarningDrop, w.Kind)
	require.Equal(t, "access_programs", w.Asked)

	call = callOver(t, []Option{WithBaseURL(azureV1), WithModel("gpt-6.2-sol")}, human, extra)
	require.Equal(t, "chat", call.outcome(), "the field moves no call on Azure")
}
