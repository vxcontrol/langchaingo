package openai

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/vxcontrol/langchaingo/llms"
)

func sendForWarnings(t *testing.T, model string, opts ...llms.CallOption) *llms.ContentResponse {
	t.Helper()

	resp, _ := sendForWarningsWith(t, model, nil, opts...)
	return resp
}

func sendForWarningsWith(
	t *testing.T, model string, client []Option, opts ...llms.CallOption,
) (*llms.ContentResponse, map[string]any) {
	t.Helper()

	const completion = `{"id":"x","object":"chat.completion","created":1,"model":"m",` +
		`"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],` +
		`"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`

	var body []byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, completion)
	}))
	t.Cleanup(srv.Close)

	llm, err := New(append([]Option{WithBaseURL(srv.URL), WithToken("test"), WithModel(model)}, client...)...)
	if err != nil {
		t.Fatalf("New() error: %v", err)
	}
	resp, err := llm.GenerateContent(context.Background(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, opts...)
	if err != nil {
		t.Fatalf("GenerateContent() error: %v", err)
	}
	var sent map[string]any
	if err := json.Unmarshal(body, &sent); err != nil {
		t.Fatalf("the request body is not JSON: %v", err)
	}
	return resp, sent
}

func warningFor(t *testing.T, resp *llms.ContentResponse, option string) llms.Warning {
	t.Helper()

	for _, w := range resp.Warnings {
		if w.Option == option {
			return w
		}
	}
	t.Fatalf("no warning for %s, got %v", option, resp.Warnings)
	return llms.Warning{}
}

func TestTheCallerLearnsWhatTheSamplingPolicyTookAway(t *testing.T) {
	t.Parallel()

	resp := sendForWarnings(t, "gpt-5",
		llms.WithTemperature(0.2), llms.WithTopP(0.9),
		llms.WithLogProbs(true), llms.WithTopLogProbs(3))

	temperature := warningFor(t, resp, "WithTemperature")
	if temperature.Kind != llms.WarningDrop || temperature.Asked != "0.2" || temperature.Sent != "" {
		t.Errorf("temperature warning = %+v", temperature)
	}
	if temperature.Model != "gpt-5" {
		t.Errorf("temperature warning names model %q", temperature.Model)
	}

	for _, option := range []string{"WithTopP", "WithLogProbs", "WithTopLogProbs"} {
		if got := warningFor(t, resp, option); got.Kind != llms.WarningDrop || got.Sent != "" {
			t.Errorf("%s warning = %+v", option, got)
		}
	}
}

func TestADroppedTemperatureOfZeroIsReported(t *testing.T) {
	t.Parallel()

	resp, sent := sendForWarningsWith(t, "gpt-5", nil, llms.WithTemperature(0))

	if _, ok := sent["temperature"]; ok {
		t.Fatalf("gpt-5 takes no temperature, got body %v", sent)
	}
	if w := warningFor(t, resp, "WithTemperature"); w.Kind != llms.WarningDrop || w.Asked != "0" {
		t.Errorf("temperature warning = %+v", w)
	}
}

func TestAnUntouchedRequestCarriesNoWarnings(t *testing.T) {
	t.Parallel()

	resp := sendForWarnings(t, "gpt-4o", llms.WithTemperature(0.2), llms.WithTopP(0.9))
	if len(resp.Warnings) != 0 {
		t.Errorf("want no warnings on a model that keeps sampling, got %v", resp.Warnings)
	}
}

func TestPenaltiesRefusedByTheFamilyAreReported(t *testing.T) {
	t.Parallel()

	resp := sendForWarnings(t, "grok-4",
		llms.WithFrequencyPenalty(0.7), llms.WithPresencePenalty(0.4))

	for option, asked := range map[string]string{
		"WithFrequencyPenalty": "0.7", "WithPresencePenalty": "0.4",
	} {
		w := warningFor(t, resp, option)
		if w.Kind != llms.WarningDrop || w.Asked != asked || w.Sent != "" {
			t.Errorf("%s warning = %+v", option, w)
		}
	}
}

func TestAnEffortLoweredToWhatTheModelTakesIsReported(t *testing.T) {
	t.Parallel()

	resp := sendForWarnings(t, "gpt-5.1", llms.WithReasoning(llms.ReasoningXHigh, 0))

	w := warningFor(t, resp, "WithReasoning")
	if w.Kind != llms.WarningClamp || w.Asked != "xhigh" || w.Sent != "high" {
		t.Errorf("reasoning warning = %+v", w)
	}
}

func TestAnEffortOnAModelThatSendsNoneIsReported(t *testing.T) {
	t.Parallel()

	resp := sendForWarnings(t, "gpt-4o", llms.WithReasoning(llms.ReasoningHigh, 0))

	w := warningFor(t, resp, "WithReasoning")
	if w.Kind != llms.WarningDrop || w.Asked != "high" || w.Sent != "" {
		t.Errorf("reasoning warning = %+v", w)
	}
}

func TestAnAnswerLimitRaisedForTheBudgetIsReported(t *testing.T) {
	t.Parallel()

	resp, sent := sendForWarningsWith(t, "claude-sonnet-4-5", nil,
		llms.WithMaxTokens(1000), llms.WithReasoning(llms.ReasoningMedium, 4096))

	w := warningFor(t, resp, "WithMaxTokens")
	if w.Kind != llms.WarningClamp || w.Asked != "1000" || w.Sent != "2048" {
		t.Errorf("max-tokens warning = %+v, want the 2048 the anthropic door raises the same call to", w)
	}
	if got := sent["max_completion_tokens"]; got != float64(2048) {
		t.Errorf("max_completion_tokens on the wire = %v, want the 2048 the warning reports", got)
	}
	if thinking, _ := sent["thinking"].(map[string]any); thinking["budget_tokens"] != float64(1024) {
		t.Errorf("thinking on the wire = %v, want the budget capped to the vendor floor 1024", sent["thinking"])
	}
}

func TestAThinkingBudgetAboveTheModelCapIsReported(t *testing.T) {
	t.Parallel()

	resp, sent := sendForWarningsWith(t, "dashscope/qwen3-max", nil,
		llms.WithMaxTokens(4096), llms.WithReasoning(llms.ReasoningNone, 100000))

	w := warningFor(t, resp, "WithReasoning")
	if w.Kind != llms.WarningClamp || w.Asked != "100000 tokens" {
		t.Errorf("reasoning warning = %+v (all: %v)", w, resp.Warnings)
	}
	if wire := fmt.Sprintf("%v tokens", sent["thinking_budget"]); w.Sent != wire {
		t.Errorf("the warning reports %q sent, the wire carries %s", w.Sent, wire)
	}
}

func TestASmallAnswerLimitDoesNotClampTheDashScopeBudget(t *testing.T) {
	t.Parallel()

	resp := sendForWarnings(t, "dashscope/qwen3-max",
		llms.WithMaxTokens(4096), llms.WithReasoning(llms.ReasoningNone, 30000))

	for _, w := range resp.Warnings {
		if w.Option == "WithReasoning" {
			t.Errorf("the answer limit alone must not clamp a DashScope thinking budget: %+v", w)
		}
	}
}

func TestABudgetThisDoorSendsAsAnEffortIsReportedWithTheEffort(t *testing.T) {
	t.Parallel()

	resp := sendForWarnings(t, "anthropic/claude-sonnet-5",
		llms.WithMaxTokens(4096), llms.WithReasoning(llms.ReasoningNone, 30000))

	w := warningFor(t, resp, "WithReasoning")
	if w.Kind != llms.WarningSubstitute || w.Asked != "30000 tokens" || w.Sent != "high" {
		t.Errorf("reasoning warning = %+v (all: %v)", w, resp.Warnings)
	}
}

func TestABudgetTheThinkingObjectCarriesIsNotReported(t *testing.T) {
	t.Parallel()

	resp := sendForWarnings(t, "claude-sonnet-4-5",
		llms.WithMaxTokens(8192), llms.WithReasoning(llms.ReasoningNone, 2048))

	if len(resp.Warnings) != 0 {
		t.Errorf("the budget reached the wire as asked, got %v", resp.Warnings)
	}
}

func TestAnEffortReplacedByABudgetIsReported(t *testing.T) {
	t.Parallel()

	resp := sendForWarnings(t, "dashscope/qwen3.8-plus",
		llms.WithMaxTokens(8192), llms.WithReasoning(llms.ReasoningHigh, 4096))

	w := warningFor(t, resp, "WithReasoning")
	if w.Kind != llms.WarningDrop || w.Asked != "high" || w.Sent != "" {
		t.Errorf("reasoning warning = %+v (all: %v)", w, resp.Warnings)
	}
}

func reasoningWarnings(resp *llms.ContentResponse) []llms.Warning {
	var found []llms.Warning
	for _, w := range resp.Warnings {
		if w.Option == "WithReasoning" {
			w.Reason = ""
			found = append(found, w)
		}
	}
	return found
}

func TestTheEffortInTheReasoningObjectIsReadBack(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		asked llms.ReasoningEffort
		want  []llms.Warning
	}{
		{llms.ReasoningHigh, nil},
		{llms.ReasoningXHigh, []llms.Warning{{
			Kind: llms.WarningClamp, Option: "WithReasoning", Model: "gpt-5.1", Asked: "xhigh", Sent: "high",
		}}},
	} {
		resp, sent := sendForWarningsWith(t, "gpt-5.1", []Option{WithModernReasoningFormat()},
			llms.WithReasoning(tc.asked, 0))

		object, _ := sent["reasoning"].(map[string]any)
		if object["effort"] != "high" {
			t.Errorf("%s: reasoning on the wire = %v", tc.asked, sent["reasoning"])
		}
		if got := reasoningWarnings(resp); !slices.Equal(got, tc.want) {
			t.Errorf("%s: reasoning warnings = %v, want %v", tc.asked, got, tc.want)
		}
	}
}

func TestTheBudgetInTheReasoningObjectIsReadBack(t *testing.T) {
	t.Parallel()

	client := []Option{WithModernReasoningFormat(), WithUsingReasoningMaxTokens()}
	for _, tc := range []struct {
		asked int
		wire  float64
		want  []llms.Warning
	}{
		{4096, 4096, nil},
		{40000, 10922, []llms.Warning{{
			Kind: llms.WarningClamp, Option: "WithReasoning", Model: "anthropic/claude-sonnet-4-5",
			Asked: "40000 tokens", Sent: "10922 tokens",
		}}},
	} {
		resp, sent := sendForWarningsWith(t, "anthropic/claude-sonnet-4-5", client,
			llms.WithReasoning(llms.ReasoningNone, tc.asked), llms.WithMaxTokens(16384))

		object, _ := sent["reasoning"].(map[string]any)
		if object["max_tokens"] != tc.wire {
			t.Errorf("%d tokens: reasoning on the wire = %v", tc.asked, sent["reasoning"])
		}
		if got := reasoningWarnings(resp); !slices.Equal(got, tc.want) {
			t.Errorf("%d tokens: reasoning warnings = %v, want %v", tc.asked, got, tc.want)
		}
	}
}

func TestAZeroPenaltyIsNotALoss(t *testing.T) {
	t.Parallel()

	resp := sendForWarnings(t, "grok-4",
		llms.WithFrequencyPenalty(0), llms.WithPresencePenalty(0))

	if len(resp.Warnings) != 0 {
		t.Errorf("no penalty was asked for, got %v", resp.Warnings)
	}
}

func TestAZeroTopKIsNotALoss(t *testing.T) {
	t.Parallel()

	resp := sendForWarnings(t, "gpt-5", llms.WithTopK(0))
	if len(resp.Warnings) != 0 {
		t.Errorf("no top-k was asked for, got %v", resp.Warnings)
	}
}

func TestOptionsThisDoorReadsNowhereAreReported(t *testing.T) {
	t.Parallel()

	resp := sendForWarnings(t, "gpt-4o",
		llms.WithCandidateCount(3), llms.WithMinLength(10),
		llms.WithMaxLength(4096), llms.WithResponseMIMEType("application/json"))

	for option, asked := range map[string]string{
		"WithCandidateCount": "3", "WithMinLength": "10",
		"WithMaxLength": "4096", "WithResponseMIMEType": "application/json",
	} {
		w := warningFor(t, resp, option)
		if w.Kind != llms.WarningDrop || w.Asked != asked {
			t.Errorf("%s warning = %+v", option, w)
		}
	}
}

func TestFieldsThisEndpointRefusesStayOffTheWire(t *testing.T) {
	t.Parallel()

	body := sendForWire(t, "gpt-4o", llms.WithTopK(7), llms.WithRepetitionPenalty(1.1))

	for _, field := range []string{`"top_k"`, `"repetition_penalty"`} {
		if strings.Contains(body, field) {
			t.Errorf("%s reached the wire; OpenAI answers 400 on it: %s", field, body)
		}
	}
}

func TestAFieldTheEndpointRefusesIsReported(t *testing.T) {
	t.Parallel()

	resp := sendForWarnings(t, "gpt-4o", llms.WithTopK(7), llms.WithRepetitionPenalty(1.1))

	for option, asked := range map[string]string{"WithTopK": "7", "WithRepetitionPenalty": "1.1"} {
		w := warningFor(t, resp, option)
		if w.Kind != llms.WarningDrop || w.Asked != asked {
			t.Errorf("%s warning = %+v", option, w)
		}
	}
}

func TestAVendorThatTakesTopKStillGetsIt(t *testing.T) {
	t.Parallel()

	body := sendForWire(t, "zai/glm-4.5-air", llms.WithTopK(7))

	if !strings.Contains(body, `"top_k":7`) {
		t.Errorf("glm takes top_k and answered 200 to it; the wire lost it: %s", body)
	}
}

func TestMiniMaxGetsNoTopKItsAPIHasNoFieldFor(t *testing.T) {
	t.Parallel()

	for _, route := range []struct{ baseURL, model string }{
		{miniMaxHostURL, "MiniMax-M3"}, {miniMaxHostURL, "MiniMax-M2.7"},
		{"http://api.minimaxi.com/v1", "MiniMax-M2.7-highspeed"}, {gatewayBaseURL, "minimax/MiniMax-M3"},
		{"http://api-us.minimax.io/v1", "MiniMax-M3"},
		{"http://api.minimax.cn/v1", "MiniMax-M3"},
		{miniMaxHostURL, "DeepSeek-Flash"}, {gatewayBaseURL, "minimax/DeepSeek-Flash"},
	} {
		body, resp := sendToHost(t, route.baseURL, route.model, llms.WithTopK(40))
		if _, sent := body["top_k"]; sent {
			t.Errorf("%s: MiniMax's API documents no top_k, got body: %v", route.model, body)
		}
		w := warningFor(t, resp, "WithTopK")
		if w.Kind != llms.WarningDrop || w.Asked != "40" || !strings.Contains(w.Reason, "no top_k") {
			t.Errorf("%s: top-k warning = %+v", route.model, w)
		}
	}
}

func TestMiniMaxM3RunsOnFixedSampling(t *testing.T) {
	t.Parallel()

	sampling := []llms.CallOption{
		llms.WithTemperature(0.3), llms.WithTopP(0),
		llms.WithPresencePenalty(0.2), llms.WithFrequencyPenalty(0.1),
	}
	for _, route := range []struct{ baseURL, model string }{
		{miniMaxHostURL, "MiniMax-M3"}, {miniMaxHostURL, "MiniMax-M3.1-Flash"},
		{"http://api.minimax.cn/v1", "MiniMax-M3"}, {gatewayBaseURL, "minimax/MiniMax-M3"},
	} {
		body, resp := sendToHost(t, route.baseURL, route.model, sampling...)
		for _, field := range []string{"temperature", "top_p", "presence_penalty", "frequency_penalty"} {
			if _, sent := body[field]; sent {
				t.Errorf("%s on %s: %s is fixed by MiniMax and must stay off the wire: %v",
					route.model, route.baseURL, field, body)
			}
		}
		for _, option := range []string{"WithTemperature", "WithTopP", "WithPresencePenalty", "WithFrequencyPenalty"} {
			if got := warningFor(t, resp, option); got.Kind != llms.WarningDrop || !strings.Contains(got.Reason, "fixed sampling") {
				t.Errorf("%s: %s warning = %+v", route.model, option, got)
			}
		}
	}

	for _, route := range []struct{ baseURL, model string }{
		{miniMaxHostURL, "MiniMax-M2.7"}, {openRouterBaseURL, "minimax/minimax-m3"},
	} {
		body, resp := sendToHost(t, route.baseURL, route.model, llms.WithTemperature(0.3), llms.WithTopP(0.5))
		if body["temperature"] != 0.3 || body["top_p"] != 0.5 {
			t.Errorf("%s on %s: only M3 on MiniMax's API runs on fixed sampling, got body: %v",
				route.model, route.baseURL, body)
		}
		for _, w := range resp.Warnings {
			if strings.Contains(w.Reason, "fixed sampling") {
				t.Errorf("%s on %s: the host does not fix the sampling, got %+v", route.model, route.baseURL, w)
			}
		}
	}
}

func TestMiniMaxOnAnotherHostKeepsTopK(t *testing.T) {
	t.Parallel()

	for _, route := range []struct{ baseURL, model string }{
		{gatewayBaseURL, "openrouter/minimax/minimax-m3"}, {gatewayBaseURL, "minimax.minimax-m2.5"},
		{openRouterBaseURL, "minimax/minimax-m3"}, {"http://vllm.internal:8000/v1", "MiniMax-M2.5"},
		{"http://api.hcnsec.cn/v1", "MiniMax-M2.7"}, {"http://opencode.ai/zen/go/v1", "minimax-m3"},
	} {
		if body, _ := sendToHost(t, route.baseURL, route.model, llms.WithTopK(40)); body["top_k"] != float64(40) {
			t.Errorf("%s on %s: only MiniMax's own API lacks top_k, got body: %v", route.model, route.baseURL, body)
		}
	}
}

func TestTheDoorThatMergesExtraBodyReportsNoLoss(t *testing.T) {
	t.Parallel()

	extra := llms.WithExtraBody(map[string]any{"enable_thinking": false})

	body := sendForWire(t, "gpt-4o", extra)
	if !strings.Contains(body, `"enable_thinking":false`) {
		t.Errorf("extra body did not reach the wire: %s", body)
	}

	resp := sendForWarnings(t, "gpt-4o", extra)
	if len(resp.Warnings) != 0 {
		t.Errorf("this door merges extra body, nothing is lost, got %v", resp.Warnings)
	}
}

func TestTheNeutralOptionAndTheDoorOptionAreTheSame(t *testing.T) {
	t.Parallel()

	fields := map[string]any{"enable_thinking": false}
	for name, opt := range map[string]llms.CallOption{
		"neutral": llms.WithExtraBody(fields),
		"door":    WithExtraBody(fields),
	} {
		if body := sendForWire(t, "gpt-4o", opt); !strings.Contains(body, `"enable_thinking":false`) {
			t.Errorf("%s option lost the fields: %s", name, body)
		}
	}
}

func TestAVendorThatKeepsSamplingWhileThinkingKeepsIt(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"glm-5.3", "zai/glm-5.3", "kimi-k2-thinking"} {
		body := sendForWire(t, model,
			llms.WithTemperature(0.2), llms.WithTopP(0.9),
			llms.WithReasoning(llms.ReasoningHigh, 0))

		if !strings.Contains(body, `"temperature":0.2`) {
			t.Errorf("%s: the caller's temperature did not reach the wire: %s", model, body)
		}
		if !strings.Contains(body, `"top_p":0.9`) {
			t.Errorf("%s: the caller's top_p did not reach the wire: %s", model, body)
		}
	}
}

func TestOpenAIsOwnReasoningModelsStillLoseTheirSampling(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"gpt-5.1", "o3-mini", "gpt-5-pro"} {
		body := sendForWire(t, model,
			llms.WithTemperature(0.2), llms.WithTopP(0.9),
			llms.WithReasoning(llms.ReasoningHigh, 0))

		if strings.Contains(body, `"temperature":0.2`) {
			t.Errorf("%s: this endpoint refuses a sampling temperature while thinking: %s", model, body)
		}
		if strings.Contains(body, `"top_p"`) {
			t.Errorf("%s: this endpoint refuses top_p while thinking: %s", model, body)
		}
	}
}

func TestClaudeOnThisDoorStillLosesItsSampling(t *testing.T) {
	t.Parallel()

	body := sendForWire(t, "claude-sonnet-4-5",
		llms.WithTemperature(0.2), llms.WithTopP(0.9),
		llms.WithReasoning(llms.ReasoningHigh, 4096))

	if strings.Contains(body, `"temperature":0.2`) {
		t.Errorf("thinking claude takes temperature 1: %s", body)
	}
	if strings.Contains(body, `"top_p"`) {
		t.Errorf("thinking claude takes no top_p below 0.95 or beside a temperature: %s", body)
	}
}

func TestMinPStaysOffOpenAIsOwnEndpoint(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"gpt-4o", "o3-mini", "gpt-5.1", "chatgpt-4o-latest"} {
		if body := sendForWire(t, model, llms.WithMinP(0.05)); strings.Contains(body, `"min_p"`) {
			t.Errorf("%s: this endpoint refuses the whole request on min_p: %s", model, body)
		}
	}

	resp := sendForWarnings(t, "gpt-4o", llms.WithMinP(0.05))
	w := warningFor(t, resp, "WithMinP")
	if w.Kind != llms.WarningDrop || w.Asked != "0.05" {
		t.Errorf("min-p warning = %+v", w)
	}
}

func TestAVendorThatTakesMinPStillGetsIt(t *testing.T) {
	t.Parallel()

	body := sendForWire(t, "zai/glm-4.5-air", llms.WithMinP(0.05))
	if !strings.Contains(body, `"min_p":0.05`) {
		t.Errorf("this vendor takes min_p; the wire lost it: %s", body)
	}
}

func TestAZeroMinPIsNotALoss(t *testing.T) {
	t.Parallel()

	if resp := sendForWarnings(t, "gpt-4o", llms.WithMinP(0)); len(resp.Warnings) != 0 {
		t.Errorf("no min-p was asked for, got %v", resp.Warnings)
	}
}

func TestMetadataSetAfterExtraBodyDoesNotDiscardIt(t *testing.T) {
	t.Parallel()

	fields := map[string]any{"enable_thinking": false}
	orders := map[string][]llms.CallOption{
		"extra body first": {llms.WithExtraBody(fields), llms.WithMetadata(map[string]any{"user": "u1"})},
		"metadata first":   {llms.WithMetadata(map[string]any{"user": "u1"}), llms.WithExtraBody(fields)},
	}
	for name, opts := range orders {
		if body := sendForWire(t, "gpt-4o", opts...); !strings.Contains(body, `"enable_thinking":false`) {
			t.Errorf("%s: the extra body did not reach the wire: %s", name, body)
		}
	}
}

func TestAdaptiveWithToolsNoLongerRefusesTheRequest(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"gpt-5.4-mini", "gpt-5.4-nano", "gpt-5.5"} {
		body := sendForWire(t, model,
			llms.WithAdaptiveReasoning(llms.ReasoningNone), llms.WithTools([]llms.Tool{weatherTool()}))

		if strings.Contains(body, `"reasoning_effort"`) {
			t.Errorf("%s: the vendor serves an effort with tools on another API only: %s", model, body)
		}
		if !strings.Contains(body, `"tools"`) {
			t.Errorf("%s: the request lost its tools: %s", model, body)
		}
	}
}

func TestAnEffortNamedAlongsideAdaptiveStillTravels(t *testing.T) {
	t.Parallel()

	body := sendForWire(t, "gpt-5.1", llms.WithAdaptiveReasoning(llms.ReasoningLow))
	if !strings.Contains(body, `"reasoning_effort":"low"`) {
		t.Errorf("a named effort is a depth, not a hand-off: %s", body)
	}
}

func TestDelegatedDepthOnAModelThatWillNotReasonIsReported(t *testing.T) {
	t.Parallel()

	optIn := sendForWarnings(t, "gpt-5.1", llms.WithAdaptiveReasoning(llms.ReasoningNone))
	w := warningFor(t, optIn, "WithAdaptiveReasoning")
	if w.Kind != llms.WarningDrop || w.Asked != "adaptive" || w.Sent != "" {
		t.Errorf("opt-in model warning = %+v", w)
	}

	_, withTools := hostCall(t, azureV1, "gpt-5.6",
		llms.WithAdaptiveReasoning(llms.ReasoningNone), llms.WithTools([]llms.Tool{weatherTool()}))
	w = withTools["WithAdaptiveReasoning"]
	if w.Kind != llms.WarningSubstitute || w.Sent != "none" {
		t.Errorf("forced-disable warning = %+v", w)
	}
}

func TestDelegatedDepthOnAModelThatReasonsAnywayIsSilent(t *testing.T) {
	t.Parallel()

	resp := sendForWarnings(t, "o3-mini", llms.WithAdaptiveReasoning(llms.ReasoningNone))
	if len(resp.Warnings) != 0 {
		t.Errorf("nothing was lost, got %v", resp.Warnings)
	}
}

func TestDelegatedDepthOnAModelThatDoesNotReasonIsReported(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"gpt-4o", "gpt-4.1", "gpt-5.1-chat-latest"} {
		resp := sendForWarnings(t, model, llms.WithAdaptiveReasoning(llms.ReasoningNone))
		var reported []llms.Warning
		for _, w := range resp.Warnings {
			if w.Option == "WithAdaptiveReasoning" {
				reported = append(reported, w)
			}
		}
		if len(reported) != 1 {
			t.Fatalf("%s: one lost request is one warning, got %v", model, reported)
		}
		if w := reported[0]; w.Kind != llms.WarningDrop || w.Asked != "adaptive" || w.Sent != "" {
			t.Errorf("%s: the lost request must be reported as WithReasoning's is, got %+v", model, w)
		}
	}
}

func TestKimiModelsWithFixedSamplingGetNoneOfIt(t *testing.T) {
	t.Parallel()

	sampling := []llms.CallOption{
		llms.WithTemperature(0.3), llms.WithTopP(0.5),
		llms.WithPresencePenalty(0.2), llms.WithFrequencyPenalty(0.1),
	}
	const moonshot = "http://api.moonshot.ai/v1"
	for _, tc := range []struct {
		baseURL, model string
		opts           []llms.CallOption
	}{
		{moonshot, "kimi-k3", sampling},
		{gatewayBaseURL, "moonshot/kimi-k3", sampling},
		{"http://api.moonshot.cn/v1", "kimi-k2.7-code", sampling},
		{moonshot, "kimi-k2.7-code-highspeed", sampling},
		{moonshot, "kimi-k2.6", slices.Concat(sampling, []llms.CallOption{llms.WithReasoningDisabled()})},
		{dashScopeBaseURL, "kimi-k3", sampling},
		{gatewayBaseURL, "dashscope/kimi-k3", sampling},
		{"http://maas.qwencloudapi.com/compatible-mode/v1", "kimi-k3", sampling},
		{gatewayBaseURL, "qwencloud/kimi-k3", sampling},
		{gatewayBaseURL, "kimi-k3", sampling},
		{"http://litellm.internal:4000/v1", "kimi-k2.7-code", sampling},
	} {
		body, resp := sendToHost(t, tc.baseURL, tc.model, tc.opts...)
		for _, field := range []string{"temperature", "top_p", "presence_penalty", "frequency_penalty"} {
			if _, sent := body[field]; sent {
				t.Errorf("%s: %s is fixed by the vendor and must stay off the wire: %v", tc.model, field, body)
			}
		}
		for _, option := range []string{"WithTemperature", "WithTopP", "WithPresencePenalty", "WithFrequencyPenalty"} {
			if got := warningFor(t, resp, option); got.Kind != llms.WarningDrop {
				t.Errorf("%s: %s warning = %+v", tc.model, option, got)
			}
		}
	}
}

func TestKimiOutsideItsFixedHostsKeepsItsSampling(t *testing.T) {
	t.Parallel()

	sampling := []llms.CallOption{llms.WithTemperature(0.3), llms.WithTopP(0.5), llms.WithPresencePenalty(0.2)}
	for _, route := range []struct{ baseURL, model string }{
		{dashScopeBaseURL, "kimi-k2.7-code"}, {dashScopeBaseURL, "kimi-k2.6"},
		{openRouterBaseURL, "moonshotai/kimi-k2.6"},
		{"http://api.atlascloud.ai/v1", "moonshotai/kimi-k2.6"},
		{"http://vllm.internal:8000/v1", "moonshotai/Kimi-K3"},
		{"http://localhost:11434/v1", "kimi-k3:cloud"},
	} {
		body, resp := sendToHost(t, route.baseURL, route.model, sampling...)
		for field, want := range map[string]float64{"temperature": 0.3, "top_p": 0.5, "presence_penalty": 0.2} {
			if body[field] != want {
				t.Errorf("%s on %s: %s = %v, want %v", route.model, route.baseURL, field, body[field], want)
			}
		}
		for _, w := range resp.Warnings {
			if strings.Contains(w.Reason, "fixed sampling") {
				t.Errorf("%s on %s: the host does not fix the sampling, got %+v", route.model, route.baseURL, w)
			}
		}
	}
}

func TestKimiModelsOutsideTheFixedListKeepTheirSampling(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"kimi-k2-thinking", "kimi-k2-turbo-preview"} {
		body, _ := sendToHost(t, "http://api.moonshot.ai/v1", model, llms.WithTemperature(0.3), llms.WithTopP(0.5))
		if body["temperature"] != 0.3 || body["top_p"] != 0.5 {
			t.Errorf("%s: sampling the vendor does not fix must reach the wire: %v", model, body)
		}
	}
}

func TestAnInferenceSpeedThisDoorCannotSendIsReported(t *testing.T) {
	t.Parallel()

	resp, sent := sendForWarningsWith(t, "gpt-4.1", nil, llms.WithInferenceSpeed("fast"))

	if _, ok := sent["speed"]; ok {
		t.Fatalf("the door has no speed field, got body: %v", sent)
	}
	if w := warningFor(t, resp, "WithInferenceSpeed"); w.Kind != llms.WarningDrop || w.Asked != "fast" {
		t.Errorf("the lost speed must be reported, got %+v", w)
	}
}

func TestOnlyTheLogProbsTheCallerAskedForAreReportedLost(t *testing.T) {
	t.Parallel()

	for name, tc := range map[string]struct {
		opts []llms.CallOption
		want []string
	}{
		"top logprobs alone":        {[]llms.CallOption{llms.WithTopLogProbs(3)}, []string{"WithTopLogProbs"}},
		"logprobs and top logprobs": {[]llms.CallOption{llms.WithLogProbs(true), llms.WithTopLogProbs(3)}, []string{"WithLogProbs", "WithTopLogProbs"}},
	} {
		resp := sendForWarnings(t, "o3", append(tc.opts, llms.WithReasoning(llms.ReasoningHigh, 0))...)
		var got []string
		for _, w := range resp.Warnings {
			if w.Option == "WithLogProbs" || w.Option == "WithTopLogProbs" {
				got = append(got, w.Option)
			}
		}
		slices.Sort(got)
		if !slices.Equal(tc.want, got) {
			t.Errorf("%s: want %v reported lost, got %v", name, tc.want, got)
		}
	}
}
