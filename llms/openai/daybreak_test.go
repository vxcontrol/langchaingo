package openai

import (
	"context"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

// daybreakModels holds the table of OpenAI's guides/daybreak: the value a model takes, "" outside the
// program, and the approvals that open it. The last rows are releases the guide does not list, each
// read as the newest listed one below it.
var daybreakModels = []struct {
	models, value string
	blue, red     bool
}{
	{"gpt-5.6-sol gpt-5.6-terra gpt-5.6-luna gpt-6-sol gpt-6-luna", "daybreak_blue", true, true},
	{"gpt-5.6 gpt-5.6-sol-2026-07-09", "daybreak_blue", true, true},
	{"gpt-6-astra gpt-6.1-sol gpt-6.1-terra gpt-6.2-astra gpt-6.2-sol gpt-6.3-astra", "daybreak_blue", false, true},
	{"gpt-5.5-cyber-preview gpt-5.6-cyber gpt-6-cyber gpt-6.2-cyber gpt-6.2-cyber-2026-12-01", "daybreak_red", false, true},
	{"gpt-4.1 gpt-5.4-mini gpt-5.5 gpt-5.5-pro gpt-5.3-codex o4-mini gpt-daybreak-blue-latest acme-cyber-model", "", false, false},
	{"gpt-5.6-sol-pro gpt-5.6-chat-latest gpt-5.6-codex gpt-5.6-image gpt-5.6-search-api gpt-6-sol-chat-latest", "", false, false},
	{"gpt-6.2-sol-chat-latest gpt-6.2-cyber-chat-latest", "", false, false},

	{"gpt-6.1-luna", "daybreak_blue", true, true},
	{"gpt-6.4-sol gpt-6.2-terra gpt-7-astra gpt-6.2-mini", "daybreak_blue", false, true},
	{"gpt-6.3-cyber", "daybreak_red", false, true},
	{"gpt-6.4-pro", "", false, false},
}

func TestDaybreakIsAskedForOnEveryModelTheApprovalCovers(t *testing.T) {
	t.Parallel()

	human := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}
	calls := map[string][]llms.CallOption{
		"":           nil,
		"none":       {llms.WithReasoningDisabled()},
		"low":        {llms.WithReasoning(llms.ReasoningLow, 0)},
		"high":       {llms.WithReasoning(llms.ReasoningHigh, 0), llms.WithTemperature(0.3), llms.WithSeed(7)},
		"streamed":   {llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil })},
		"extra body": {llms.WithExtraBody(map[string]any{"service_tier": "flex"})},
	}
	hosts := []string{"", "https://eu.api.openai.com/v1", "https://gw.internal/openai_passthrough/v1"}
	for _, row := range daybreakModels {
		for i, model := range strings.Fields(row.models) {
			baseURL := hosts[i%len(hosts)]
			for asked, opts := range calls {
				for _, tools := range []bool{false, true} {
					if tools {
						opts = append(opts, llms.WithTools([]llms.Tool{weatherTool()}))
					}
					plain := callOver(t, []Option{WithBaseURL(baseURL), WithModel(model)}, human, opts...)
					for approval, covered := range map[Daybreak]bool{"blue": row.blue, "red": row.red, "Blue": false} {
						what := []any{"%s on %q with the approval %q, %s, tools %t", model, baseURL, approval, asked, tools}
						call := callNamingItsModel(t, model, []Option{WithBaseURL(baseURL), WithDaybreak(approval)}, human, opts...)
						if !covered || plain.err != nil {
							require.Equal(t, plain.path, call.path, what...)
							require.Equal(t, plain.raw, call.raw, what...)
							require.Equal(t, plain.err, call.err, what...)
							continue
						}
						require.NoError(t, call.err, what...)
						require.True(t, strings.HasSuffix(call.path, "/v1/responses"), what...)
						require.Equal(t, map[string]any{"cyber": row.value}, call.body["access_programs"], what...)
						_, before, _ := strings.Cut(plain.outcome(), ":")
						_, after, _ := strings.Cut(call.outcome(), ":")
						require.Equal(t, before, after, what...)
						if asked == "low" || asked == "high" {
							require.Equal(t, asked, after, what...)
						}
						if asked == "extra body" {
							require.Equal(t, "flex", call.body["service_tier"], what...)
						}
					}
				}
			}
		}
	}
}

func TestDaybreakChangesNothingOutsideOpenAIsOwnAPI(t *testing.T) {
	t.Parallel()

	human := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}
	for name, door := range map[string]struct {
		client []Option
		prefix string
	}{
		"Azure's v1 API":         {[]Option{WithBaseURL(azureV1)}, ""},
		"Azure's deployment URL": {azureDeployment(APITypeAzure), ""},
		"a deployment behind OpenAI's passthrough": {[]Option{
			WithBaseURL("https://gw.internal/openai_passthrough"), WithAPIType(APITypeAzureAD), WithAPIVersion("2025-04-01-preview"),
		}, ""},
		"a gateway":                {[]Option{WithBaseURL(gatewayBaseURL)}, ""},
		"a gateway's OpenAI route": {[]Option{WithBaseURL(gatewayBaseURL)}, "openai/"},
		"OpenRouter":               {[]Option{WithBaseURL("https://openrouter.ai/api/v1")}, "openai/"},
	} {
		for _, model := range []string{"gpt-5.6-sol", "gpt-6.2-sol", "gpt-6.2-cyber"} {
			for _, opts := range [][]llms.CallOption{nil, {lookupTool}, {llms.WithReasoning(llms.ReasoningMax, 0)}} {
				client := append([]Option{WithModel(door.prefix + model)}, door.client...)
				plain := callOver(t, client, human, opts...)
				require.NoError(t, plain.err, "%s, %s", name, model)
				asked := callOver(t, append(client, WithDaybreak(DaybreakRed)), human, opts...)
				require.Equal(t, plain.path, asked.path, "%s, %s", name, model)
				require.Equal(t, plain.raw, asked.raw, "%s, %s", name, model)
			}
		}
	}
}

func TestDaybreakLeavesACallResponsesCannotCarryAsItWas(t *testing.T) {
	t.Parallel()

	human := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}
	functionResult := append(human[:1:1], llms.MessageContent{Role: llms.ChatMessageTypeFunction, Parts: []llms.ContentPart{
		llms.ToolCallResponse{Name: "get_weather", Content: "clear"},
	}})
	stop := llms.WithStopWords([]string{"END"})
	for name, tc := range map[string]struct {
		model    string
		messages []llms.MessageContent
		opts     []llms.CallOption
		want     string
	}{
		"stop words the model refuses":                 {"gpt-6-luna", human, []llms.CallOption{stop}, "refused"},
		"stop words an unlisted release may take":      {"gpt-6.4-sol", human, []llms.CallOption{stop}, "chat"},
		"tools in the extra body, shaped for Chat":     {"gpt-6-luna", human, []llms.CallOption{weatherToolInTheExtraBody()}, "chat:none"},
		"a function's result in the history":           {"gpt-6-luna", functionResult, nil, "chat"},
		"the same with a level Chat Completions takes": {"gpt-6-luna", functionResult, []llms.CallOption{llms.WithReasoning(llms.ReasoningHigh, 0)}, "chat:high"},
	} {
		plain := callOver(t, []Option{WithModel(tc.model)}, tc.messages, tc.opts...)
		asked := callOver(t, []Option{WithModel(tc.model), WithDaybreak(DaybreakRed)}, tc.messages, tc.opts...)
		require.Equal(t, tc.want, asked.outcome(), name)
		require.Equal(t, plain.raw, asked.raw, name)
		require.Equal(t, plain.err, asked.err, name)
		if asked.err == nil {
			w := warningFor(t, asked.resp, "WithDaybreak")
			require.Equal(t, llms.WarningDrop, w.Kind, name)
			require.Equal(t, "daybreak_blue", w.Asked, name)
		}
	}

	hosted := llms.WithExtraBody(map[string]any{"tools": []any{map[string]any{"type": "web_search"}}})
	call := callOver(t, []Option{WithModel("gpt-6-luna"), WithDaybreak(DaybreakBlue)}, human, lookupTool, hosted)
	require.Equal(t, "responses", call.outcome(), "a call that goes to the Responses API anyway asks for the program")
	require.Equal(t, map[string]any{"cyber": "daybreak_blue"}, call.body["access_programs"])
}

func TestAClientWithoutDaybreakPaysNothingForIt(t *testing.T) {
	llm, opts := newUnitLLM(t, WithModel("gpt-5.6-sol")), llms.CallOptions{}
	require.Zero(t, testing.AllocsPerRun(100, func() { llm.askForDaybreak("gpt-5.6-sol", nil, &opts, nil) }))
}

func TestTheCallersAccessProgramWinsAndTakesTheCallToResponses(t *testing.T) {
	t.Parallel()

	human := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}
	standard := map[string]any{"cyber": "standard"}
	extra := map[string]any{"access_programs": standard}
	for _, client := range [][]Option{nil, {WithDaybreak(DaybreakBlue)}, {WithDaybreak(DaybreakRed)}} {
		for _, model := range []string{"gpt-4.1", "gpt-5.6-terra", "gpt-6.2-sol"} {
			for _, opts := range [][]llms.CallOption{nil, {llms.WithReasoning(llms.ReasoningLow, 0)}, {lookupTool}} {
				call := callOver(t, append(client, WithModel(model)), human, append(opts, llms.WithExtraBody(extra))...)
				require.NoError(t, call.err, model)
				require.Equal(t, "/v1/responses", call.path, model)
				require.Equal(t, standard, call.body["access_programs"], model)
			}
		}
	}

	call := callOver(t, []Option{WithModel("gpt-5.6-terra")}, human, llms.WithExtraBody(extra), llms.WithReasoningDisabled())
	require.Equal(t, "responses:none", call.outcome())
	call = callOver(t, []Option{WithModel("gpt-4.1")}, human, llms.WithExtraBody(extra), llms.WithStopWords([]string{"END"}))
	require.ErrorAs(t, call.err, new(*reasoning.ErrStopWordsUnsupported), "the field has no other API to go to")

	shared := map[string]any{"service_tier": "flex"}
	call = callOver(t, []Option{WithModel("gpt-5.6-terra"), WithDaybreak(DaybreakBlue)}, human, llms.WithExtraBody(shared))
	require.Contains(t, call.body, "access_programs")
	require.Equal(t, map[string]any{"service_tier": "flex"}, shared, "the caller's map stays the caller's")
}
