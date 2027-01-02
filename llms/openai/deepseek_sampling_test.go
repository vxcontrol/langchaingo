package openai

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/vxcontrol/langchaingo/llms"
)

func captureDeepSeekRequest(t *testing.T, model string, opts ...llms.CallOption) map[string]any {
	t.Helper()

	var body map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("read request: %v", err)
			return
		}
		if err := json.Unmarshal(raw, &body); err != nil {
			t.Errorf("decode request: %v", err)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"1","object":"chat.completion","created":1,"model":"m",`+
			`"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],`+
			`"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`)
	}))
	defer server.Close()

	llm, err := New(WithBaseURL(server.URL), WithToken("token"), WithModel(model))
	if err != nil {
		t.Fatalf("new client: %v", err)
	}
	if _, err := llm.GenerateContent(context.Background(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, opts...); err != nil {
		t.Fatalf("generate: %v", err)
	}
	return body
}

func TestDeepSeekV32KeepsCallerSamplingUntilThinkingIsAsked(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"deepseek-v3.2", "deepseek.v3.2", "us.deepseek.v3.2", "deepseek-v3.2-exp"} {
		body := captureDeepSeekRequest(t, model, llms.WithTemperature(0.25), llms.WithTopP(0.3))

		if got, want := body["temperature"], 0.25; got != want {
			t.Errorf("%s: temperature = %v, want %v", model, got, want)
		}
		if got, ok := body["top_p"]; !ok || got != 0.3 {
			t.Errorf("%s: top_p = %v (present %v), want 0.3", model, got, ok)
		}
	}
}

func TestDeepSeekV32KeepsSamplingEvenWithAnEffortOnTheWire(t *testing.T) {
	t.Parallel()

	body := captureDeepSeekRequest(t, "deepseek-v3.2",
		llms.WithTemperature(0.25), llms.WithTopP(0.3),
		llms.WithReasoning(llms.ReasoningHigh, 0))

	if got, want := body["temperature"], 0.25; got != want {
		t.Errorf("temperature = %v, want %v", got, want)
	}
	if got, ok := body["top_p"]; !ok || got != 0.3 {
		t.Errorf("top_p = %v (present %v), want 0.3", got, ok)
	}
	if got, want := body["reasoning_effort"], "high"; got != want {
		t.Errorf("reasoning_effort = %v, want %v", got, want)
	}
}

const (
	deepSeekBaseURL   = "http://api.deepseek.com"
	dashScopeBaseURL  = "http://dashscope-us.aliyuncs.com/compatible-mode/v1"
	gatewayBaseURL    = "http://litellm.example/v1"
	openRouterBaseURL = "http://openrouter.ai/api/v1"
	miniMaxHostURL    = "http://api.minimax.io/v1"
)

func sendToHost(t *testing.T, baseURL, model string, opts ...llms.CallOption) (map[string]any, *llms.ContentResponse) {
	t.Helper()

	var body map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet {
			http.NotFound(w, r)
			return
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode request: %v", err)
		}
		w.Header().Set("Content-Type", "application/json")
		if strings.HasSuffix(r.URL.Path, "/responses") {
			_, _ = io.WriteString(w, `{"id":"resp_1","status":"completed","output":[]}`)
			return
		}
		_, _ = io.WriteString(w, `{"id":"1","object":"chat.completion","created":1,"model":"m",`+
			`"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],`+
			`"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`)
	}))
	t.Cleanup(srv.Close)

	llm, err := New(WithBaseURL(baseURL), WithToken("token"), WithModel(model), WithHTTPClient(clientDialing(t, srv)))
	if err != nil {
		t.Fatalf("new client: %v", err)
	}
	resp, err := llm.GenerateContent(context.Background(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, opts...)
	if err != nil {
		t.Fatalf("generate: %v", err)
	}
	return body, resp
}

func TestDeepSeekThinkingLeavesOutTheTemperatureItIgnores(t *testing.T) {
	t.Parallel()

	sampling := []llms.CallOption{llms.WithTemperature(0.4), llms.WithTopP(0.97)}
	for name, tc := range map[string]struct {
		baseURL, model string
		opts           []llms.CallOption
	}{
		"deepseek-v4-flash":          {deepSeekBaseURL, "deepseek-v4-flash", sampling},
		"deepseek-flash":             {deepSeekBaseURL, "deepseek-flash", sampling},
		"deepseek/deepseek-flash":    {gatewayBaseURL, "deepseek/deepseek-flash", sampling},
		"deepseek-v5-flash":          {deepSeekBaseURL, "deepseek-v5-flash", sampling},
		"deepseek-v4.2-flash":        {deepSeekBaseURL, "deepseek-v4.2-flash", sampling},
		"deepseek/deepseek-v5-flash": {gatewayBaseURL, "deepseek/deepseek-v5-flash", sampling},
		"DeepSeek-Flash on MiniMax":  {miniMaxHostURL, "DeepSeek-Flash", sampling},
		"minimax/DeepSeek-Flash":     {gatewayBaseURL, "minimax/DeepSeek-Flash", sampling},
		"deepseek/deepseek-flash with an effort and thinking by object": {gatewayBaseURL, "deepseek/deepseek-flash",
			append([]llms.CallOption{llms.WithReasoning(llms.ReasoningHigh, 0), thinkingInExtraBody("enabled")}, sampling...)},
	} {
		body, resp := sendToHost(t, tc.baseURL, tc.model, tc.opts...)
		if _, ok := body["temperature"]; ok {
			t.Errorf("%s: thinking mode ignores temperature, got body: %v", name, body)
		}
		if body["top_p"] != 0.97 {
			t.Errorf("%s: top_p takes effect while thinking and must stay, got body: %v", name, body)
		}

		w := warningFor(t, resp, "WithTemperature")
		if w.Kind != llms.WarningDrop || w.Asked != "0.4" || !strings.Contains(w.Reason, "ignores temperature") {
			t.Errorf("%s: temperature warning = %+v", name, w)
		}
		for _, other := range resp.Warnings {
			if other.Option == "WithTopP" {
				t.Errorf("%s: top_p reached the wire, yet it is reported: %+v", name, other)
			}
		}
	}
}

func TestATemperatureOutOfDeepSeeksRangeIsReportedOnce(t *testing.T) {
	t.Parallel()

	for _, target := range []struct{ baseURL, model string }{
		{deepSeekBaseURL, "deepseek-v4-flash"},
		{miniMaxHostURL, "DeepSeek-Flash"},
	} {
		for name, tc := range map[string]struct {
			opts []llms.CallOption
			sent any
			want llms.Warning
		}{
			"thinking": {nil, nil, llms.Warning{Kind: llms.WarningDrop, Asked: "3"}},
			"off":      {[]llms.CallOption{llms.WithReasoningDisabled()}, 2.0, llms.Warning{Kind: llms.WarningClamp, Asked: "3", Sent: "2"}},
		} {
			body, resp := sendToHost(t, target.baseURL, target.model, append(tc.opts, llms.WithTemperature(3))...)
			if body["temperature"] != tc.sent {
				t.Errorf("%s, %s: temperature = %v, want %v", target.model, name, body["temperature"], tc.sent)
			}
			if len(resp.Warnings) != 1 {
				t.Fatalf("%s, %s: warnings = %v, want one", target.model, name, resp.Warnings)
			}
			got := resp.Warnings[0]
			if got.Option != "WithTemperature" || got.Kind != tc.want.Kind || got.Asked != tc.want.Asked || got.Sent != tc.want.Sent {
				t.Errorf("%s, %s: warning = %+v, want %+v", target.model, name, got, tc.want)
			}
		}
	}
}

func TestDeepSeekV4ProThinkingLeavesOutTheTopPItIgnores(t *testing.T) {
	t.Parallel()

	sampling := []llms.CallOption{llms.WithTemperature(0.4), llms.WithTopP(0.97)}
	for name, tc := range map[string]struct {
		baseURL, model string
		opts           []llms.CallOption
	}{
		"deepseek-v4-pro":                    {deepSeekBaseURL, "deepseek-v4-pro", sampling},
		"deepseek/deepseek-v4-pro":           {gatewayBaseURL, "deepseek/deepseek-v4-pro", sampling},
		"deepseek-v4-pro with an effort":     {deepSeekBaseURL, "deepseek-v4-pro", append([]llms.CallOption{llms.WithReasoning(llms.ReasoningHigh, 0)}, sampling...)},
		"deepseek-v4-pro thinking by object": {deepSeekBaseURL, "deepseek-v4-pro", append([]llms.CallOption{thinkingInExtraBody("enabled")}, sampling...)},
	} {
		body, resp := sendToHost(t, tc.baseURL, tc.model, tc.opts...)
		for _, field := range []string{"temperature", "top_p"} {
			if _, ok := body[field]; ok {
				t.Errorf("%s: thinking mode ignores %s on V4 Pro, got body: %v", name, field, body)
			}
		}
		for option, asked := range map[string]string{"WithTemperature": "0.4", "WithTopP": "0.97"} {
			w := warningFor(t, resp, option)
			if w.Kind != llms.WarningDrop || w.Asked != asked || !strings.Contains(w.Reason, "ignores temperature and top_p") {
				t.Errorf("%s: %s warning = %+v", name, option, w)
			}
		}
	}
}

func TestDeepSeekV4ProOutOfThinkingTakesTheTopP(t *testing.T) {
	t.Parallel()

	for name, off := range map[string]llms.CallOption{
		"reasoning disabled":          llms.WithReasoningDisabled(),
		"thinking object in the body": thinkingInExtraBody("disabled"),
		"effort none in the body":     llms.WithExtraBody(map[string]any{"reasoning_effort": "none"}),
	} {
		for _, target := range []struct{ baseURL, model string }{
			{deepSeekBaseURL, "deepseek-v4-pro"},
			{gatewayBaseURL, "deepseek/deepseek-v4-pro"},
		} {
			body, resp := sendToHost(t, target.baseURL, target.model, off, llms.WithTemperature(0.3), llms.WithTopP(0.9))
			if body["top_p"] != 0.9 || body["temperature"] != 0.3 {
				t.Errorf("%s, %s: non-thinking mode takes top_p and temperature, got body: %v", target.model, name, body)
			}
			if len(resp.Warnings) != 0 {
				t.Errorf("%s, %s: nothing was lost, got %v", target.model, name, resp.Warnings)
			}
		}
	}
}

func TestDeepSeekKeepsTheTemperatureOnceThinkingIsOff(t *testing.T) {
	t.Parallel()

	for name, off := range map[string]llms.CallOption{
		"reasoning disabled":          llms.WithReasoningDisabled(),
		"thinking object in the body": thinkingInExtraBody("disabled"),
		"effort none in the body":     llms.WithExtraBody(map[string]any{"reasoning_effort": "none"}),
	} {
		body, resp := sendToHost(t, deepSeekBaseURL, "deepseek-v4-pro", off, llms.WithTemperature(0.4))
		if body["temperature"] != 0.4 {
			t.Errorf("%s: non-thinking mode takes temperature, got body: %v", name, body)
		}
		if len(resp.Warnings) != 0 {
			t.Errorf("%s: nothing was lost, got %v", name, resp.Warnings)
		}
	}
}

func TestDeepSeekOutOfThinkingLeavesOutTheTopPItIgnores(t *testing.T) {
	t.Parallel()

	offs := map[string]llms.CallOption{
		"reasoning disabled":          llms.WithReasoningDisabled(),
		"thinking object in the body": thinkingInExtraBody("disabled"),
		"effort none in the body":     llms.WithExtraBody(map[string]any{"reasoning_effort": "none"}),
	}
	for _, target := range []struct{ baseURL, model string }{
		{deepSeekBaseURL, "deepseek-flash"},
		{gatewayBaseURL, "deepseek/deepseek-flash"},
		{deepSeekBaseURL, "deepseek-v5-flash"},
		{deepSeekBaseURL, "deepseek-v4.2-flash"},
		{miniMaxHostURL, "DeepSeek-Flash"},
	} {
		for name, off := range offs {
			body, resp := sendToHost(t, target.baseURL, target.model, off, llms.WithTemperature(0.3), llms.WithTopP(0.9))
			if _, ok := body["top_p"]; ok {
				t.Errorf("%s, %s: non-thinking mode fixes top_p at 1.0, got body: %v", target.model, name, body)
			}
			if body["temperature"] != 0.3 {
				t.Errorf("%s, %s: non-thinking mode takes temperature, got body: %v", target.model, name, body)
			}

			w := warningFor(t, resp, "WithTopP")
			if w.Kind != llms.WarningDrop || w.Asked != "0.9" || !strings.Contains(w.Reason, "ignores top_p") {
				t.Errorf("%s, %s: top_p warning = %+v", target.model, name, w)
			}
			var lost []llms.Warning
			for _, w := range resp.Warnings {
				if w.Option != "WithModel" {
					lost = append(lost, w)
				}
			}
			if len(lost) != 1 {
				t.Errorf("%s, %s: only top_p was lost, got %v", target.model, name, resp.Warnings)
			}
		}
	}

	off := llms.WithExtraBody(map[string]any{"enable_thinking": false})
	if body, _ := sendToHost(t, dashScopeBaseURL, "deepseek-v4-pro", off, llms.WithTopP(0.9)); body["top_p"] != 0.9 {
		t.Errorf("DashScope documents top_p as settable, got body: %v", body)
	}
	body, _ := sendToHost(t, openRouterBaseURL, "deepseek/deepseek-v4-pro", llms.WithReasoningDisabled(), llms.WithTopP(0.9))
	if body["top_p"] != 0.9 {
		t.Errorf("OpenRouter's deepseek/ ids are its catalog, not DeepSeek's API, got body: %v", body)
	}
}

func TestDeepSeekOnAnotherHostKeepsItsTemperatureWhileThinking(t *testing.T) {
	t.Parallel()

	effort := llms.WithReasoning(llms.ReasoningHigh, 0)
	for name, tc := range map[string]struct {
		baseURL, model string
		thinking       llms.CallOption
	}{
		"dashscope/deepseek-v4-pro":              {gatewayBaseURL, "dashscope/deepseek-v4-pro", effort},
		"openrouter/deepseek/deepseek-v4-pro":    {gatewayBaseURL, "openrouter/deepseek/deepseek-v4-pro", effort},
		"deepseek-v4-pro on DashScope":           {dashScopeBaseURL, "deepseek-v4-pro", llms.WithExtraBody(map[string]any{"enable_thinking": true})},
		"deepseek-v4-pro on DashScope, off":      {dashScopeBaseURL, "deepseek-v4-pro", llms.WithExtraBody(map[string]any{"enable_thinking": false})},
		"deepseek-v4-flash on DashScope":         {dashScopeBaseURL, "deepseek-v4-flash", effort},
		"deepseek-v5-flash on DashScope":         {dashScopeBaseURL, "deepseek-v5-flash", effort},
		"deepseek-v4-pro on a gateway":           {gatewayBaseURL, "deepseek-v4-pro", effort},
		"deepseek/deepseek-v4-pro on OpenRouter": {openRouterBaseURL, "deepseek/deepseek-v4-pro", effort},
		"deepseek/deepseek-v4-pro on Vercel":     {"http://ai-gateway.vercel.sh/v1", "deepseek/deepseek-v4-pro", effort},
		"deepseek/deepseek-v4-flash on ZenMux":   {"http://zenmux.ai/api/v1", "deepseek/deepseek-v4-flash", effort},
		"deepseek/deepseek-v4-flash on Novita":   {"http://api.novita.ai/openai", "deepseek/deepseek-v4-flash", nil},
	} {
		opts := []llms.CallOption{llms.WithTemperature(0.4)}
		if tc.thinking != nil {
			opts = append(opts, tc.thinking)
		}
		body, resp := sendToHost(t, tc.baseURL, tc.model, opts...)
		if body["temperature"] != 0.4 {
			t.Errorf("%s: only DeepSeek's own API documents temperature as ignored while thinking, got body: %v",
				name, body)
		}
		for _, w := range resp.Warnings {
			if w.Option == "WithTemperature" {
				t.Errorf("%s: temperature reached the wire, yet it is reported: %+v", name, w)
			}
		}
	}
}

func TestDeepSeekNeverGetsThePenaltiesItNoLongerSupports(t *testing.T) {
	t.Parallel()

	penalties := []llms.CallOption{llms.WithFrequencyPenalty(0.5), llms.WithPresencePenalty(0.3)}
	requests := map[string][]llms.CallOption{
		"deepseek-v4-pro":              penalties,
		"deepseek/deepseek-v4-pro":     penalties,
		"deepseek-flash":               penalties,
		"dashscope/deepseek-v4-pro":    penalties,
		"deepseek-v4-pro thinking off": append([]llms.CallOption{llms.WithReasoningDisabled()}, penalties...),
	}
	for name, opts := range requests {
		model, _, _ := strings.Cut(name, " ")

		body := captureDeepSeekRequest(t, model, opts...)
		for _, field := range []string{"frequency_penalty", "presence_penalty"} {
			if _, ok := body[field]; ok {
				t.Errorf("%s: %s takes no effect on DeepSeek, got body: %v", name, field, body)
			}
		}

		resp := sendForWarnings(t, model, opts...)
		for option, asked := range map[string]string{"WithFrequencyPenalty": "0.5", "WithPresencePenalty": "0.3"} {
			if w := warningFor(t, resp, option); w.Kind != llms.WarningDrop || w.Asked != asked {
				t.Errorf("%s: %s warning = %+v", name, option, w)
			}
		}
	}
}

func TestTopKStaysOffTheAPIsThatDoNotTakeIt(t *testing.T) {
	t.Parallel()

	for name, tc := range map[string]struct {
		baseURL, model string
		dropped        bool
	}{
		"deepseek-v4-pro on its own API":                  {deepSeekBaseURL, "deepseek-v4-pro", true},
		"deepseek/deepseek-v4-pro on a gateway":           {gatewayBaseURL, "deepseek/deepseek-v4-pro", true},
		"deepseek-flash on its own API":                   {deepSeekBaseURL, "deepseek-flash", true},
		"deepseek-v5-flash on its own API":                {deepSeekBaseURL, "deepseek-v5-flash", true},
		"deepseek-v4.2-flash on its own API":              {deepSeekBaseURL, "deepseek-v4.2-flash", true},
		"dashscope/deepseek-v4-pro on a gateway":          {gatewayBaseURL, "dashscope/deepseek-v4-pro", true},
		"deepseek-v4-pro on DashScope":                    {dashScopeBaseURL, "deepseek-v4-pro", true},
		"dashscope/kimi-k2.7-code on a gateway":           {gatewayBaseURL, "dashscope/kimi-k2.7-code", true},
		"kimi-k2.6 on DashScope":                          {dashScopeBaseURL, "kimi-k2.6", true},
		"kimi/kimi-k2.6 on DashScope":                     {dashScopeBaseURL, "kimi/kimi-k2.6", true},
		"dashscope/MiniMax-M2.5 on a gateway":             {gatewayBaseURL, "dashscope/MiniMax-M2.5", true},
		"MiniMax/MiniMax-M3 on DashScope":                 {dashScopeBaseURL, "MiniMax/MiniMax-M3", true},
		"Moonshot-Kimi-K2-Instruct on DashScope":          {dashScopeBaseURL, "Moonshot-Kimi-K2-Instruct", true},
		"dashscope/qwen3.7-plus keeps it":                 {gatewayBaseURL, "dashscope/qwen3.7-plus", false},
		"glm-5.2 on DashScope keeps it":                   {dashScopeBaseURL, "glm-5.2", false},
		"glm-5.3 on DashScope":                            {dashScopeBaseURL, "glm-5.3", true},
		"glm-5.3-prime on DashScope":                      {dashScopeBaseURL, "glm-5.3-prime", true},
		"dashscope/glm-5.3 on a gateway":                  {gatewayBaseURL, "dashscope/glm-5.3", true},
		"glm-5.4 on DashScope":                            {dashScopeBaseURL, "glm-5.4", true},
		"ZHIPU/GLM-5.3 on DashScope keeps it":             {dashScopeBaseURL, "ZHIPU/GLM-5.3", false},
		"glm-5.3 on Z.ai keeps it":                        {"http://api.z.ai/api/paas/v4", "glm-5.3", false},
		"kimi-k2.6 on a gateway's other route":            {gatewayBaseURL, "moonshot/kimi-k2.6", false},
		"deepseek-v4-pro on another route keeps it":       {gatewayBaseURL, "openrouter/deepseek/deepseek-v4-pro", false},
		"deepseek/deepseek-v4-pro on OpenRouter keeps it": {openRouterBaseURL, "deepseek/deepseek-v4-pro", false},
	} {
		body, resp := sendToHost(t, tc.baseURL, tc.model, llms.WithTopK(40))
		_, present := body["top_k"]
		if tc.dropped {
			if present {
				t.Errorf("%s: the vendor's API takes no top_k, got body: %v", name, body)
			}
			if w := warningFor(t, resp, "WithTopK"); w.Kind != llms.WarningDrop || w.Asked != "40" {
				t.Errorf("%s: top_k warning = %+v", name, w)
			}
		} else if body["top_k"] != float64(40) {
			t.Errorf("%s: top_k must reach the wire, got body: %v", name, body)
		}
	}
}

func TestRepetitionPenaltyStaysOffTheGLMModelStudioServesWithoutIt(t *testing.T) {
	t.Parallel()

	for name, tc := range map[string]struct {
		baseURL, model string
		dropped        bool
	}{
		"glm-5.3 on DashScope":                {dashScopeBaseURL, "glm-5.3", true},
		"glm-5.3-prime on DashScope":          {dashScopeBaseURL, "glm-5.3-prime", true},
		"dashscope/glm-5.3 on a gateway":      {gatewayBaseURL, "dashscope/glm-5.3", true},
		"glm-5.4 on DashScope":                {dashScopeBaseURL, "glm-5.4", true},
		"ZHIPU/GLM-5.3 on DashScope keeps it": {dashScopeBaseURL, "ZHIPU/GLM-5.3", false},
		"glm-5.2 on DashScope keeps it":       {dashScopeBaseURL, "glm-5.2", false},
		"qwen3.8-max on DashScope keeps it":   {dashScopeBaseURL, "qwen3.8-max", false},
		"glm-5.3 on Z.ai keeps it":            {"http://api.z.ai/api/paas/v4", "glm-5.3", false},
	} {
		body, resp := sendToHost(t, tc.baseURL, tc.model, llms.WithRepetitionPenalty(1.05))
		_, present := body["repetition_penalty"]
		if tc.dropped {
			if present {
				t.Errorf("%s: Model Studio serves the model without repetition_penalty, got body: %v", name, body)
			}
			if w := warningFor(t, resp, "WithRepetitionPenalty"); w.Kind != llms.WarningDrop || w.Asked != "1.05" {
				t.Errorf("%s: repetition_penalty warning = %+v", name, w)
			}
		} else if body["repetition_penalty"] != 1.05 {
			t.Errorf("%s: repetition_penalty must reach the wire, got body: %v", name, body)
		}
	}
}

func thinkingInExtraBody(kind string) llms.CallOption {
	return llms.WithExtraBody(map[string]any{"thinking": map[string]any{"type": kind}})
}

func TestChatVariantsKeepTheTemperatureTheCallerSet(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"gpt-5.2-chat", "gpt-5.2-chat-latest", "gpt-5-chat"} {
		body := captureDeepSeekRequest(t, model,
			llms.WithTemperature(0.3), llms.WithReasoning(llms.ReasoningHigh, 0))
		if body["temperature"] != 0.3 {
			t.Errorf("%s must keep the caller's temperature, got body: %v", model, body)
		}
	}
}

func TestPenaltiesStayOffTheDoorsThatRefuseThem(t *testing.T) {
	t.Parallel()

	for _, model := range []string{
		"grok-4.6", "grok-4-1-fast", "grok-4-1-fast-non-reasoning", "grok-3", "grok-3-mini",
		"grok-3-mini-beta", "grok-4.20-0309-non-reasoning", "xai/grok-4.6",
	} {
		body := captureDeepSeekRequest(t, model,
			llms.WithFrequencyPenalty(0.5), llms.WithPresencePenalty(0.5))
		if _, ok := body["frequency_penalty"]; ok {
			t.Errorf("%s answers that it does not support the parameter, got body: %v", model, body)
		}
		if _, ok := body["presence_penalty"]; ok {
			t.Errorf("%s answers that it does not support the parameter, got body: %v", model, body)
		}
	}

	for _, model := range []string{"gpt-5.4", "glm-5.2", "mistral-medium-latest"} {
		body := captureDeepSeekRequest(t, model,
			llms.WithFrequencyPenalty(0.5), llms.WithPresencePenalty(0.5))
		if body["frequency_penalty"] != 0.5 || body["presence_penalty"] != 0.5 {
			t.Errorf("%s takes both penalties and must keep receiving them, got body: %v", model, body)
		}
	}
}

func TestLogProbsReachTheWireAndYieldToThinking(t *testing.T) {
	t.Parallel()

	t.Run("asked", func(t *testing.T) {
		t.Parallel()

		body := captureDeepSeekRequest(t, "gpt-4.1", llms.WithLogProbs(true), llms.WithTopLogProbs(3))
		if body["logprobs"] != true {
			t.Errorf("logprobs must reach the wire, got body: %v", body)
		}
		if body["top_logprobs"] != float64(3) {
			t.Errorf("top_logprobs must reach the wire, got body: %v", body)
		}
	})

	t.Run("not asked", func(t *testing.T) {
		t.Parallel()

		body := captureDeepSeekRequest(t, "gpt-4.1")
		if _, ok := body["logprobs"]; ok {
			t.Errorf("an unset logprobs must stay off the wire, got body: %v", body)
		}
		if _, ok := body["top_logprobs"]; ok {
			t.Errorf("an unset top_logprobs must stay off the wire, got body: %v", body)
		}
	})

	t.Run("a thinking generation drops them like the sampling params", func(t *testing.T) {
		t.Parallel()

		body := captureDeepSeekRequest(t, "gpt-5.4",
			llms.WithLogProbs(true), llms.WithTopLogProbs(3), llms.WithReasoning(llms.ReasoningHigh, 0))
		if _, ok := body["logprobs"]; ok {
			t.Errorf("gpt-5.4 takes logprobs only at the none effort, got body: %v", body)
		}
		if _, ok := body["top_logprobs"]; ok {
			t.Errorf("gpt-5.4 takes top_logprobs only at the none effort, got body: %v", body)
		}
	})

	t.Run("the same generation at the none effort keeps them", func(t *testing.T) {
		t.Parallel()

		body := captureDeepSeekRequest(t, "gpt-5.4",
			llms.WithLogProbs(true), llms.WithTopLogProbs(3), llms.WithReasoningDisabled())
		if body["reasoning_effort"] != "none" {
			t.Fatalf("the disable must reach the wire as none, got body: %v", body)
		}
		if body["logprobs"] != true || body["top_logprobs"] != float64(3) {
			t.Errorf("gpt-5.4 takes logprobs at the none effort, got body: %v", body)
		}
	})
}

func TestDeepSeekIDsOnAPublicProviderKeepTheTopK(t *testing.T) {
	t.Parallel()

	for _, baseURL := range []string{"http://ai-gateway.vercel.sh/v1", "http://zenmux.ai/api/v1", "http://api.novita.ai/openai"} {
		body, resp := sendToHost(t, baseURL, "deepseek/deepseek-v4-pro", llms.WithTopK(40))
		if body["top_k"] != float64(40) {
			t.Errorf("%s: the provider's catalogue id is not DeepSeek's API, got body: %v", baseURL, body)
		}
		for _, w := range resp.Warnings {
			if w.Option == "WithTopK" {
				t.Errorf("%s: top_k reached the wire, yet it is reported: %+v", baseURL, w)
			}
		}
	}

	body, _ := sendToHost(t, gatewayBaseURL, "deepseek/deepseek-v4-pro", llms.WithTopK(40))
	if _, ok := body["top_k"]; ok {
		t.Errorf("the gateway's deepseek route is DeepSeek's API, which has no top_k, got body: %v", body)
	}
}

func TestDeepSeekAPIGetsNoN(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct{ baseURL, model string }{
		{deepSeekBaseURL, "deepseek-v4-pro"},
		{deepSeekBaseURL, "deepseek-flash"},
		{gatewayBaseURL, "deepseek/deepseek-v4-pro"},
	} {
		body, resp := sendToHost(t, tc.baseURL, tc.model, llms.WithN(1))
		if _, ok := body["n"]; ok {
			t.Errorf("%s on %s: DeepSeek's API has no n field, got body: %v", tc.model, tc.baseURL, body)
		}
		for _, w := range resp.Warnings {
			if w.Option == "WithN" {
				t.Errorf("%s on %s: one choice is all the API returns, yet n=1 is reported: %+v", tc.model, tc.baseURL, w)
			}
		}

		body, resp = sendToHost(t, tc.baseURL, tc.model, llms.WithN(3))
		if _, ok := body["n"]; ok {
			t.Errorf("%s on %s: DeepSeek's API has no n field, got body: %v", tc.model, tc.baseURL, body)
		}
		if w := warningFor(t, resp, "WithN"); w.Kind != llms.WarningDrop || w.Asked != "3" {
			t.Errorf("%s on %s: the caller asked for three choices and gets one, got %+v", tc.model, tc.baseURL, w)
		}
	}

	body, _ := sendToHost(t, openRouterBaseURL, "deepseek/deepseek-v4-pro", llms.WithN(3))
	if body["n"] != float64(3) {
		t.Errorf("OpenRouter's catalogue id is not DeepSeek's API, got body: %v", body)
	}
}
