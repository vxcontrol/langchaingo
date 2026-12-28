package openai

import (
	"cmp"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/httputil"
	"github.com/vxcontrol/langchaingo/internal/httprr"
	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

const (
	xaiHostURL      = "http://api.x.ai/v1"
	moonshotHostURL = "http://api.moonshot.ai/v1"
	mistralHostURL  = "http://api.mistral.ai/v1"
)

type vendorModelAPI struct {
	mu       sync.Mutex
	answers  map[string]string
	lookups  []string
	body     map[string]any
	warnings []llms.Warning
}

func (a *vendorModelAPI) llm(t *testing.T, baseURL, model string, opts ...Option) *LLM {
	t.Helper()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		a.mu.Lock()
		defer a.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		if r.Method == http.MethodGet {
			a.lookups = append(a.lookups, r.URL.Path)
			answer, ok := a.answers[r.URL.Path]
			if !ok {
				http.NotFound(w, r)
				return
			}
			_, _ = io.WriteString(w, answer)
			return
		}
		_ = json.NewDecoder(r.Body).Decode(&a.body)
		_, _ = io.WriteString(w, `{"id":"1","object":"chat.completion","created":1,"model":"m",`+
			`"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`)
	}))
	t.Cleanup(srv.Close)

	llm, err := New(append([]Option{
		WithBaseURL(baseURL), WithToken("token"), WithModel(model), WithHTTPClient(clientDialing(t, srv)),
	}, opts...)...)
	require.NoError(t, err)
	return llm
}

func (a *vendorModelAPI) send(
	t *testing.T, llm *LLM, messages []llms.MessageContent, opts ...llms.CallOption,
) (map[string]any, map[string]llms.Warning, error) {
	t.Helper()

	a.mu.Lock()
	a.body = nil
	a.mu.Unlock()
	resp, err := llm.GenerateContent(context.Background(), messages, opts...)
	warnings := map[string]llms.Warning{}
	a.mu.Lock()
	defer a.mu.Unlock()
	a.warnings = nil
	if resp != nil {
		a.warnings = resp.Warnings
		for _, w := range resp.Warnings {
			warnings[w.Option] = w
		}
	}
	return a.body, warnings, err
}

func (a *vendorModelAPI) reported(option string) []string {
	a.mu.Lock()
	defer a.mu.Unlock()
	var reported []string
	for _, w := range a.warnings {
		if w.Option == option {
			reported = append(reported, string(w.Kind)+" "+w.Asked)
		}
	}
	return reported
}

func (a *vendorModelAPI) ask(t *testing.T, llm *LLM, opts ...llms.CallOption) (map[string]any, map[string]llms.Warning) {
	t.Helper()

	body, warnings, err := a.send(t, llm, []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, opts...)
	require.NoError(t, err)
	return body, warnings
}

func (a *vendorModelAPI) asked() []string {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.lookups
}

const grokReport = `{"id":"grok-4.8","object":"model","owned_by":"xai","aliases":[],` +
	`"capabilities":{"reasoning_effort":["high","low"],"default_reasoning_effort":"high"}}`

type modelDoer struct {
	bodyDoer
	report  string
	lookups int
}

func (d *modelDoer) Do(req *http.Request) (*http.Response, error) {
	if req.Method == http.MethodGet {
		d.lookups++
		return cannedDoer(d.report).Do(req)
	}
	return d.bodyDoer.Do(req)
}

func TestAnEmptyModelRefreshKeepsTheLastVendorReport(t *testing.T) {
	t.Parallel()

	for name, tc := range map[string]struct {
		host, model, good, refresh, effort string
	}{
		"xAI null capabilities":  {xaiHostURL, "grok-4.8", grokReport, `{"capabilities":null}`, "low"},
		"xAI missing efforts":    {xaiHostURL, "grok-4.8", grokReport, `{"capabilities":{}}`, "low"},
		"Moonshot missing model": {moonshotHostURL, "kimi-k3.5", moonshotListing, `{"data":[{"id":"kimi-k3","supports_reasoning":true}]}`, ""},
		"Moonshot missing flag":  {moonshotHostURL, "kimi-k3.5", moonshotListing, `{"data":[{"id":"kimi-k3.5"}]}`, ""},
		"Mistral missing record": {mistralHostURL, "mistral-small-2610", mistralCard("mistral-small-2610", true), `{}`, "high"},
		"Mistral missing flag":   {mistralHostURL, "mistral-small-2610", mistralCard("mistral-small-2610", true), `{"capabilities":{}}`, "high"},
	} {
		t.Run(name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				doer := &modelDoer{report: tc.good}
				llm := newUnitLLM(t, WithBaseURL(tc.host), WithModel(tc.model), WithHTTPClient(doer))
				for i := range 2 {
					if i == 1 {
						doer.report = tc.refresh
						time.Sleep(time.Hour)
					}
					_, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
						llms.WithReasoning("medium", 0))
					require.NoError(t, err)
					require.Equal(t, i+1, doer.lookups)
					var body map[string]any
					require.NoError(t, json.Unmarshal(doer.body, &body))
					if tc.effort == "" {
						require.NotContains(t, body, "reasoning_effort")
					} else {
						require.Equal(t, tc.effort, body["reasoning_effort"])
					}
				}
			})
		})
	}
}

func TestAGrokModelTheTablesDoNotListTakesTheEffortsXAIReports(t *testing.T) {
	t.Parallel()

	api := &vendorModelAPI{answers: map[string]string{"/v1/models/grok-4.8": grokReport}}
	llm := api.llm(t, xaiHostURL, "grok-4.8")
	for range 2 {
		body, warnings := api.ask(t, llm, llms.WithReasoning(llms.ReasoningMedium, 0))
		assert.Equal(t, "low", body["reasoning_effort"], "grok-4.7, whose rules grok-4.8 inherits, takes medium")
		assert.Equal(t, llms.WarningClamp, warnings["WithReasoning"].Kind)
		assert.Contains(t, warnings["WithReasoning"].Reason, "the API reports")
		assert.Contains(t, warnings["WithModel"].Reason, "what the API reports")

		body, _ = api.ask(t, llm, llms.WithReasoning(llms.ReasoningXHigh, 0))
		assert.Equal(t, "high", body["reasoning_effort"])
	}
	assert.Equal(t, []string{"/v1/models/grok-4.8"}, api.asked(), "the model is asked about once per TTL")

	api = &vendorModelAPI{}
	body, warnings := api.ask(t, api.llm(t, xaiHostURL, "grok-4.8"), llms.WithReasoning(llms.ReasoningMedium, 0))
	assert.Equal(t, "medium", body["reasoning_effort"], "without the endpoint the inherited rules decide")
	assert.NotContains(t, warnings["WithModel"].Reason, "API reports")
	assert.Len(t, api.asked(), 1)
}

func TestAGrokModelXAIReportsWithoutEffortsGetsNoEffortField(t *testing.T) {
	t.Parallel()

	api := &vendorModelAPI{answers: map[string]string{
		"/v1/models/grok-4.8": `{"id":"grok-4.8","aliases":[],"capabilities":{"reasoning_effort":[]}}`,
	}}
	body, warnings := api.ask(t, api.llm(t, xaiHostURL, "grok-4.8"), llms.WithReasoning(llms.ReasoningHigh, 0))
	assert.NotContains(t, body, "reasoning_effort")
	assert.Equal(t, llms.WarningDrop, warnings["WithReasoning"].Kind)
	assert.Contains(t, warnings["WithReasoning"].Reason, "the API reports no effort values")

	api = &vendorModelAPI{answers: map[string]string{
		"/v1/models/grok-4.8": `{"id":"grok-4.8","aliases":[],"capabilities":{"reasoning_effort":["none"]}}`,
	}}
	body, _ = api.ask(t, api.llm(t, xaiHostURL, "grok-4.8"), llms.WithReasoning(llms.ReasoningHigh, 0))
	assert.NotContains(t, body, "reasoning_effort", "none is the disable token, not an effort")

	api = &vendorModelAPI{answers: map[string]string{
		"/v1/models/grok-4.8": `{"id":"grok-4.8","aliases":[],"capabilities":null}`,
	}}
	body, _ = api.ask(t, api.llm(t, xaiHostURL, "grok-4.8"), llms.WithReasoning(llms.ReasoningHigh, 0))
	assert.Equal(t, "high", body["reasoning_effort"], "a model without capabilities reports nothing")
}

func TestXAIIsNotAskedWhereTheTablesDecide(t *testing.T) {
	t.Parallel()

	high := llms.WithReasoning(llms.ReasoningHigh, 0)
	for name, call := range map[string]struct {
		baseURL, model string
		opts           []Option
		call           []llms.CallOption
	}{
		"a documented release":         {xaiHostURL, "grok-4.7", nil, []llms.CallOption{high}},
		"a model without effort":       {xaiHostURL, "grok-4.20-0309-reasoning", nil, []llms.CallOption{high}},
		"a gateway route":              {gatewayBaseURL, "xai/grok-4.8", nil, []llms.CallOption{high}},
		"the lookup switched off":      {xaiHostURL, "grok-4.8", []Option{WithoutModelLookup()}, []llms.CallOption{high}},
		"a call without reasoning":     {xaiHostURL, "grok-4.8", nil, nil},
		"xAI's report has no thinking": {xaiHostURL, "grok-4.8", nil, []llms.CallOption{llms.WithTemperature(0.5)}},
	} {
		api := &vendorModelAPI{answers: map[string]string{"/v1/models/grok-4.8": grokReport}}
		api.ask(t, api.llm(t, call.baseURL, call.model, call.opts...), call.call...)
		assert.Empty(t, api.asked(), name)
	}
}

func TestTheOffSwitchFollowsTheEffortsXAIReports(t *testing.T) {
	t.Parallel()

	api := &vendorModelAPI{answers: map[string]string{"/v1/models/grok-4.8": grokReport}}
	body, _, err := api.send(t, api.llm(t, xaiHostURL, "grok-4.8"),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, llms.WithReasoningDisabled())
	var refusal *reasoning.ErrReasoningOffUnsupported
	require.ErrorAs(t, err, &refusal, "xAI reports no none for the model")
	assert.Nil(t, body, "the refusal comes before the request")

	api = &vendorModelAPI{answers: map[string]string{
		"/v1/models/grok-4.8": `{"id":"grok-4.8","aliases":[],"capabilities":{"reasoning_effort":["low","high","none"]}}`,
	}}
	body, warnings := api.ask(t, api.llm(t, xaiHostURL, "grok-4.8"), llms.WithReasoningDisabled())
	assert.Equal(t, "none", body["reasoning_effort"])
	assert.NotContains(t, warnings, "WithReasoningDisabled", "the vendor, not inheritance, says none is taken")

	api = &vendorModelAPI{}
	body, warnings = api.ask(t, api.llm(t, xaiHostURL, "grok-4.8"), llms.WithReasoningDisabled())
	assert.Equal(t, "none", body["reasoning_effort"], "without the endpoint the inherited rules decide")
	assert.Equal(t, llms.WarningInherit, warnings["WithReasoningDisabled"].Kind)

	empty := `{"id":"m","aliases":[],"capabilities":{"reasoning_effort":[]}}`
	api = &vendorModelAPI{answers: map[string]string{"/v1/models/grok-3": empty}}
	body, _ = api.ask(t, api.llm(t, xaiHostURL, "grok-3"), llms.WithReasoningDisabled())
	assert.NotContains(t, body, "reasoning_effort", "a model that does not reason has nothing to switch off")

	api = &vendorModelAPI{answers: map[string]string{"/v1/models/grok-4-fast-reasoning": empty}}
	_, _, err = api.send(t, api.llm(t, xaiHostURL, "grok-4-fast-reasoning"),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, llms.WithReasoningDisabled())
	require.ErrorAs(t, err, &refusal, "a model the tables name as reasoning, with no effort field, cannot be switched off")
	assert.Len(t, api.asked(), 1)

	api = &vendorModelAPI{answers: map[string]string{"/v1/models/grok-4.8": empty}}
	body, warnings = api.ask(t, api.llm(t, xaiHostURL, "grok-4.8"), llms.WithReasoningDisabled())
	assert.NotContains(t, body, "reasoning_effort")
	assert.Equal(t, llms.WarningInherit, warnings["WithReasoningDisabled"].Kind,
		"that the model reasons comes only from the release it follows")
}

const moonshotListing = `{"object":"list","data":[` +
	`{"id":"kimi-k3","object":"model","owned_by":"moonshot","context_length":262144,"supports_reasoning":true},` +
	`{"id":"kimi-k3.5","object":"model","owned_by":"moonshot","context_length":262144,"supports_reasoning":false},` +
	`{"id":"moonshot-v1-8k","object":"model","owned_by":"moonshot","context_length":8192,"supports_reasoning":true}]}`

func TestAKimiModelMoonshotReportsAsNotThinkingIsSentNoThinking(t *testing.T) {
	t.Parallel()

	api := &vendorModelAPI{answers: map[string]string{"/v1/models": moonshotListing}}
	llm := api.llm(t, moonshotHostURL, "kimi-k3.5")
	body, warnings := api.ask(t, llm, llms.WithReasoning(llms.ReasoningHigh, 0))
	assert.NotContains(t, body, "reasoning_effort", "kimi-k3, whose rules kimi-k3.5 inherits, takes high")
	assert.NotContains(t, body, "thinking")
	assert.Equal(t, []string{"drop high"}, api.reported("WithReasoning"), "one option is reported once")
	assert.Contains(t, warnings["WithModel"].Reason, "what the API reports")

	api.ask(t, llm, llms.WithReasoning(llms.ReasoningNone, 4096))
	assert.Equal(t, []string{"drop 4096 tokens"}, api.reported("WithReasoning"), "a budget is reported as the budget asked")

	body, warnings = api.ask(t, llm, llms.WithReasoningDisabled())
	assert.NotContains(t, body, "reasoning_effort")
	assert.NotContains(t, body, "thinking")
	assert.NotContains(t, warnings, "WithReasoningDisabled", "a model that does not think needs no off switch")
	assert.Equal(t, []string{"/v1/models"}, api.asked())

	api = &vendorModelAPI{}
	_, warnings = api.ask(t, api.llm(t, moonshotHostURL, "kimi-k3.5"), llms.WithReasoningDisabled())
	assert.Equal(t, llms.WarningInherit, warnings["WithReasoningDisabled"].Kind, "kimi-k3 cannot switch thinking off")
	body, _ = api.ask(t, api.llm(t, moonshotHostURL, "kimi-k3.5"), llms.WithReasoning(llms.ReasoningHigh, 0))
	assert.Equal(t, "high", body["reasoning_effort"])
}

func TestAKimiModelThatDoesNotThinkCanBeForcedToCallATool(t *testing.T) {
	t.Parallel()

	forced := []llms.CallOption{
		llms.WithTools([]llms.Tool{astraTool()}),
		llms.WithToolChoice(llms.ToolChoice{Type: "function", Function: &llms.FunctionReference{Name: astraTool().Function.Name}}),
	}
	messages := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "look it up")}

	api := &vendorModelAPI{answers: map[string]string{"/v1/models": moonshotListing}}
	body, _, err := api.send(t, api.llm(t, moonshotHostURL, "kimi-k3.5"), messages, forced...)
	require.NoError(t, err)
	assert.NotEmpty(t, body["tool_choice"])

	api = &vendorModelAPI{}
	_, _, err = api.send(t, api.llm(t, moonshotHostURL, "kimi-k3.5"), messages, forced...)
	require.Error(t, err, "Moonshot refuses a forced tool while a Kimi model thinks")

	api = &vendorModelAPI{answers: map[string]string{
		"/v1/models": `{"object":"list","data":[{"id":"kimi-thinking-preview","supports_reasoning":true}]}`,
	}}
	body, _, err = api.send(t, api.llm(t, moonshotHostURL, "kimi-thinking-preview"), messages,
		append(forced, llms.WithReasoning(llms.ReasoningHigh, 0))...)
	var refusal *reasoning.ErrForcedToolChoiceUnsupported
	require.ErrorAs(t, err, &refusal, "a model Moonshot reports as thinking is refused a forced tool while it thinks")
	assert.Nil(t, body)
}

func TestMoonshotIsNotAskedWhereTheTablesDecide(t *testing.T) {
	t.Parallel()

	for name, call := range map[string]struct{ baseURL, model string }{
		"a documented release":        {moonshotHostURL, "kimi-k3"},
		"a model the tables name":     {moonshotHostURL, "kimi-latest"},
		"a product the tables refuse": {moonshotHostURL, "kimi-k2-thinking-turbo"},
		"a gateway route":             {gatewayBaseURL, "moonshot/kimi-k3.5"},
	} {
		api := &vendorModelAPI{answers: map[string]string{"/v1/models": moonshotListing}}
		api.ask(t, api.llm(t, call.baseURL, call.model), llms.WithReasoning(llms.ReasoningHigh, 0))
		assert.Empty(t, api.asked(), name)
	}

	api := &vendorModelAPI{answers: map[string]string{"/v1/models": moonshotListing}}
	api.ask(t, api.llm(t, moonshotHostURL, "kimi-k3.5"))
	assert.Empty(t, api.asked(), "a call that forces no tool and asks nothing of reasoning decides nothing the report changes")

	api = &vendorModelAPI{answers: map[string]string{"/v1/models": `{"object":"list","data":[{"id":"kimi-k3"}]}`}}
	body, _ := api.ask(t, api.llm(t, moonshotHostURL, "kimi-k3.5"), llms.WithReasoning(llms.ReasoningHigh, 0))
	assert.Equal(t, "high", body["reasoning_effort"], "a model missing from the listing follows the tables")
	assert.Len(t, api.asked(), 1)

	api = &vendorModelAPI{answers: map[string]string{"/v1/models": moonshotListing}}
	body, _ = api.ask(t, api.llm(t, moonshotHostURL, "moonshot-v1-8k"), llms.WithReasoningDisabled())
	assert.NotContains(t, body, "reasoning_effort", "Mistral's disable token is not Moonshot's")
	assert.Len(t, api.asked(), 1)
}

func mistralCard(id string, reasons bool) string {
	card, _ := json.Marshal(map[string]any{
		"id": id, "object": "model", "type": "base", "aliases": []string{},
		"capabilities": map[string]bool{"completion_chat": true, "function_calling": true, "reasoning": reasons},
	})
	return string(card)
}

func TestAMistralModelTheAPIReportsAsReasoningIsSentReasoningEffort(t *testing.T) {
	t.Parallel()

	answers := map[string]string{"/v1/models/mistral-small-2610": mistralCard("mistral-small-2610", true)}
	api := &vendorModelAPI{answers: answers}
	llm := api.llm(t, mistralHostURL, "mistral-small-2610", WithPreserveReasoningContent())
	body, warnings := api.ask(t, llm, llms.WithReasoning(llms.ReasoningMedium, 0))
	assert.Equal(t, "high", body["reasoning_effort"])
	assert.Equal(t, llms.WarningClamp, warnings["WithReasoning"].Kind)

	body, warnings = api.ask(t, llm, llms.WithReasoningDisabled())
	assert.NotContains(t, body, "reasoning_effort", "the family turns thinking off by leaving the field out")
	assert.NotContains(t, warnings, "WithReasoningDisabled")

	body, _, err := api.send(t, llm, replayHistory())
	require.NoError(t, err)
	messages, _ := body["messages"].([]any)
	require.Len(t, messages, 5)
	turn, _ := messages[1].(map[string]any)
	assert.Equal(t, []any{
		map[string]any{"type": "thinking", "thinking": []any{map[string]any{"type": "text", "text": "text turn thought"}}},
		map[string]any{"type": "text", "text": "answered in text"},
	}, turn["content"], "the model's own thinking goes back as Mistral takes it")
	assert.Equal(t, []string{"/v1/models/mistral-small-2610"}, api.asked())

	api = &vendorModelAPI{answers: map[string]string{
		"/v1/models/mistral-small-2610": mistralCard("mistral-small-2610", false),
	}}
	llm = api.llm(t, mistralHostURL, "mistral-small-2610")
	body, warnings = api.ask(t, llm, llms.WithReasoning(llms.ReasoningMedium, 0))
	assert.NotContains(t, body, "reasoning_effort")
	assert.Equal(t, llms.WarningDrop, warnings["WithReasoning"].Kind)
	body, _ = api.ask(t, llm, llms.WithReasoningDisabled())
	assert.NotContains(t, body, "reasoning_effort")

	api = &vendorModelAPI{}
	body, _ = api.ask(t, api.llm(t, mistralHostURL, "mistral-small-2610"), llms.WithReasoning(llms.ReasoningMedium, 0))
	assert.NotContains(t, body, "reasoning_effort", "the tables take an unlisted Mistral model for one that does not reason")
}

func TestAnUnlistedMistralModelTakesTheEffortsItsCardLists(t *testing.T) {
	t.Parallel()

	card := func(id string, efforts ...string) *vendorModelAPI {
		body, err := json.Marshal(map[string]any{
			"id": id, "object": "model", "capabilities": map[string]bool{"reasoning": true}, "reasoning_efforts": efforts,
		})
		require.NoError(t, err)
		return &vendorModelAPI{answers: map[string]string{"/v1/models/" + id: string(body)}}
	}

	api := card("mistral-5-flash", "low", "high", "max")
	llm := api.llm(t, mistralHostURL, "mistral-5-flash")
	for asked, sent := range map[llms.ReasoningEffort]string{
		llms.ReasoningLow: "low", llms.ReasoningHigh: "high", llms.ReasoningMax: "max", llms.ReasoningMedium: "low",
	} {
		body, warnings := api.ask(t, llm, llms.WithReasoning(asked, 0))
		assert.Equal(t, sent, body["reasoning_effort"], asked)
		assert.Equal(t, sent != string(asked), warnings["WithReasoning"].Kind == llms.WarningClamp, asked)
	}
	body, _ := api.ask(t, llm)
	assert.NotContains(t, body, "reasoning_effort")
	body, _, err := api.send(t, llm, []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, llms.WithReasoningDisabled())
	var refusal *reasoning.ErrReasoningOffUnsupported
	require.ErrorAs(t, err, &refusal, "the card lists no none")
	assert.Nil(t, body)

	api = card("mistral-6-large", "none", "high")
	body, warnings := api.ask(t, api.llm(t, mistralHostURL, "mistral-6-large"), llms.WithReasoningDisabled())
	assert.Equal(t, "none", body["reasoning_effort"])
	assert.NotContains(t, warnings, "WithReasoningDisabled", "the card lists none")

	api = card("mistral-6-flash", "none", "high")
	llm = api.llm(t, mistralHostURL, "mistral-6-flash")
	body, warnings = api.ask(t, llm, llms.WithReasoning(llms.ReasoningLow, 0))
	assert.Equal(t, "high", body["reasoning_effort"], "the card decides before the release the name follows")
	assert.Equal(t, llms.WarningClamp, warnings["WithReasoning"].Kind)
	body, _ = api.ask(t, llm, llms.WithReasoningDisabled())
	assert.Equal(t, "none", body["reasoning_effort"])

	api = &vendorModelAPI{}
	body, _ = api.ask(t, api.llm(t, mistralHostURL, "mistral-6-flash"), llms.WithReasoning(llms.ReasoningMax, 0), llms.WithTemperature(0.5))
	assert.Equal(t, "max", body["reasoning_effort"], "without a card the name follows mistral-5-flash")
	assert.NotContains(t, body, "temperature")

	const tuned = "ft:mistral-small-2610:hotel-desk:20261012"
	api = card(tuned, "none", "high")
	body, _ = api.ask(t, api.llm(t, mistralHostURL, tuned), llms.WithReasoning(llms.ReasoningHigh, 0))
	assert.Equal(t, "high", body["reasoning_effort"], "a fine-tune takes what its own card reports")

	const unknown = "labs-ember-1"
	api = card(unknown, "none", "high")
	body, _ = api.ask(t, api.llm(t, mistralHostURL, unknown), llms.WithReasoning(llms.ReasoningLow, 0))
	assert.Equal(t, "high", body["reasoning_effort"], "a product no table names takes what its card reports")
}

func TestAReasoningMistralModelOutsideTheOmissionFamilyIsSwitchedOffWithNone(t *testing.T) {
	t.Parallel()

	api := &vendorModelAPI{answers: map[string]string{
		"/v1/models/mistral-large-2610": mistralCard("mistral-large-2610", true),
	}}
	body, warnings := api.ask(t, api.llm(t, mistralHostURL, "mistral-large-2610"), llms.WithReasoningDisabled())
	assert.Equal(t, "none", body["reasoning_effort"])
	assert.Equal(t, llms.WarningSubstitute, warnings["WithReasoningDisabled"].Kind)
	assert.Equal(t, "none", warnings["WithReasoningDisabled"].Sent)
}

func TestWhatMistralDocumentsForLarge4WinsOverWhatItsAPIReports(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"mistral-large-4", "mistral-large-4-0", "mistral-large-latest"} {
		api := &vendorModelAPI{answers: map[string]string{"/v1/models/" + model: mistralCard(model, false)}}
		llm := api.llm(t, mistralHostURL, model, WithPreserveReasoningContent())
		body, _ := api.ask(t, llm, llms.WithReasoning(llms.ReasoningMedium, 0))
		assert.Equal(t, "medium", body["reasoning_effort"], model)

		_, _, err := api.send(t, llm, replayHistory(), llms.WithReasoningDisabled())
		var refusal *reasoning.ErrReasoningOffUnsupported
		require.ErrorAs(t, err, &refusal, model)
		assert.Empty(t, api.asked(), model)
	}
}

func TestMistralIsNotAskedWhereTheTablesDecide(t *testing.T) {
	t.Parallel()

	for name, call := range map[string]struct{ baseURL, model string }{
		"a documented reasoning model": {mistralHostURL, "mistral-small-latest"},
		"GLM on Mistral":               {mistralHostURL, "zai-glm-5-3"},
		"a gateway route":              {gatewayBaseURL, "mistral/mistral-small-2610"},
	} {
		api := &vendorModelAPI{answers: map[string]string{
			"/v1/models/" + call.model: mistralCard(call.model, false),
		}}
		api.ask(t, api.llm(t, call.baseURL, call.model), llms.WithReasoning(llms.ReasoningHigh, 0))
		assert.Empty(t, api.asked(), name)
	}

	api := &vendorModelAPI{answers: map[string]string{
		"/v1/models/mistral-small-2610": mistralCard("mistral-small-2610", true),
	}}
	llm := api.llm(t, mistralHostURL, "mistral-small-2610", WithPreserveReasoningContent())
	api.ask(t, llm)
	_, _, err := api.send(t, llm, []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "first"),
		llms.TextParts(llms.ChatMessageTypeAI, "answered without thinking"),
		llms.TextParts(llms.ChatMessageTypeHuman, "second"),
	})
	require.NoError(t, err)
	assert.Empty(t, api.asked(), "a call that asks nothing of reasoning and replays no thinking decides nothing the report changes")
}

func TestMistralsModelCardIsReadForReasoning(t *testing.T) {
	httprr.SkipIfNoCredentialsAndRecordingMissing(t, "MISTRAL_API_KEY")
	transport := httputil.DefaultTransport
	if base := os.Getenv("MISTRAL_BASE_URL"); base != "" {
		transport = &httputil.ApiKeyTransport{Transport: transport, BaseURL: base}
	}
	rr := httprr.OpenForTest(t, transport)
	if rr.Replaying() {
		t.Parallel()
	}
	token := "test-api-key"
	if !rr.Replaying() {
		token = cmp.Or(os.Getenv("MISTRAL_API_KEY"), token)
	}
	llm, err := New(WithBaseURL("https://api.mistral.ai/v1"), WithToken(token), WithHTTPClient(rr.Client()))
	require.NoError(t, err)

	for model, reasons := range map[string]bool{"mistral-small-latest": true, "codestral-latest": false} {
		report, err := llm.mistralReport(t.Context(), model)
		require.NoError(t, err)
		require.NotNil(t, report.thinks, model)
		assert.Equal(t, reasons, *report.thinks, model)
	}
}
