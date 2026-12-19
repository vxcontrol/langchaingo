package anthropic_test

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/anthropic"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

func TestAnUnlistedClaudeVersionIsSentTheShapeOfTheReleaseItFollows(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"claude-opus-6", "claude-opus-5-6", "claude-opus-4-10"} {
		body, _ := captureMessagesRequestModel(t, model,
			llms.WithReasoning(llms.ReasoningHigh, 0), llms.WithTemperature(0.7))
		thinking, _ := body["thinking"].(map[string]any)
		require.Equal(t, "adaptive", thinking["type"], "%s: %v", model, body)
		require.NotContains(t, thinking, "budget_tokens", model)
		require.NotContains(t, body, "temperature", model)
		config, _ := body["output_config"].(map[string]any)
		require.Equal(t, "high", config["effort"], "%s: %v", model, body)
	}
}

func generateRecording(t *testing.T, model string, opts ...llms.CallOption) (map[string]any, *llms.ContentResponse, error) {
	t.Helper()

	var body map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(raw, &body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"msg","type":"message","role":"assistant","model":"m",` +
			`"content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`))
	}))
	t.Cleanup(srv.Close)

	llm, err := anthropic.New(anthropic.WithToken("test-key"), anthropic.WithBaseURL(srv.URL), anthropic.WithModel(model))
	require.NoError(t, err)
	resp, err := llm.GenerateContent(t.Context(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, opts...)
	return body, resp, err
}

func inheritWarnings(resp *llms.ContentResponse) map[string]llms.Warning {
	byOption := map[string]llms.Warning{}
	if resp == nil {
		return byOption
	}
	for _, w := range resp.Warnings {
		if w.Kind == llms.WarningInherit {
			byOption[w.Option] = w
		}
	}
	return byOption
}

func TestAnUnlistedClaudeVersionIsSentWhatItsReleaseWouldRefuse(t *testing.T) {
	t.Parallel()

	body, resp, err := generateRecording(t, "claude-opus-6", llms.WithReasoningDisabled())
	require.NoError(t, err)
	thinking, _ := body["thinking"].(map[string]any)
	require.Equal(t, "disabled", thinking["type"], "%v", body)
	warnings := inheritWarnings(resp)
	require.Contains(t, warnings, "WithModel")
	require.Equal(t, "off", warnings["WithReasoningDisabled"].Sent)

	tool := llms.Tool{Type: "function", Function: &llms.FunctionDefinition{
		Name: "lookup", Parameters: map[string]any{"type": "object"},
	}}
	body, resp, err = generateRecording(t, "claude-sonnet-6",
		llms.WithTools([]llms.Tool{tool}), llms.WithToolChoice(llms.ToolChoice{
			Type: "function", Function: &llms.FunctionReference{Name: "lookup"},
		}))
	require.NoError(t, err)
	choice, _ := body["tool_choice"].(map[string]any)
	require.Equal(t, "lookup", choice["name"], "%v", body)
	require.Equal(t, "lookup", inheritWarnings(resp)["WithToolChoice"].Sent)

	_, _, err = generateRecording(t, "claude-opus-5-5", llms.WithReasoningDisabled())
	var refusal *reasoning.ErrReasoningOffUnsupported
	require.ErrorAs(t, err, &refusal, "the documented release keeps its refusal")
}

func TestAnUnlistedClaudeVersionIsSentTheDisableAndEffortItsLineDocuments(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"claude-fable-6", "claude-mythos-6"} {
		body, resp, err := generateRecording(t, model, llms.WithReasoningDisabled())
		require.NoError(t, err)
		require.NotContains(t, body, "thinking", "no %s release documents a disable: %v", model, body)
		warning, recorded := inheritWarnings(resp)["WithReasoningDisabled"]
		require.True(t, recorded, model)
		require.Empty(t, warning.Sent, model)
	}

	body, resp, err := generateRecording(t, "claude-haiku-5", llms.WithReasoning(llms.ReasoningMinimal, 0))
	require.NoError(t, err)
	config, _ := body["output_config"].(map[string]any)
	require.Equal(t, "low", config["effort"], "%v", body)
	require.Equal(t, "low", inheritWarnings(resp)["WithReasoning"].Sent)
}

func TestAnInheritedSchemaRefusalSendsTheSchema(t *testing.T) {
	t.Parallel()

	doer := &messageDoer{answer: `{"content":[{"type":"text","text":"{}"}],"stop_reason":"end_turn"}`}
	llm, err := anthropic.New(anthropic.WithToken("token"), anthropic.WithHTTPClient(doer), anthropic.WithoutModelLookup())
	require.NoError(t, err)
	schema := llms.WithStructuredOutput(llms.StructuredOutputConfig{
		Name: "answer", Schema: json.RawMessage(`{"type":"object","additionalProperties":false}`),
	})
	_, err = ask(t, llm, "claude-opus-4-1", schema)
	var unsupported *llms.ErrStructuredOutputUnsupported
	require.ErrorAs(t, err, &unsupported)
	require.Empty(t, doer.body)

	resp, err := ask(t, llm, "claude-opus-4-2", schema)
	require.NoError(t, err)
	var body map[string]any
	require.NoError(t, json.Unmarshal(doer.body, &body))
	require.Equal(t, map[string]any{"format": map[string]any{
		"type": "json_schema", "schema": map[string]any{"type": "object", "additionalProperties": false},
	}}, body["output_config"])
	warnings := inheritWarnings(resp)
	require.Contains(t, warnings, "WithModel")
	require.Equal(t, "answer", warnings["WithStructuredOutput"].Asked)
	require.Equal(t, "answer", warnings["WithStructuredOutput"].Sent)
}

func listedReleaseLLM(t *testing.T, model string) (*anthropic.LLM, *[]string) {
	t.Helper()

	requests := &[]string{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		*requests = append(*requests, r.Method+" "+r.URL.Path+" "+string(raw))
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"msg","type":"message","role":"assistant","model":"m",` +
			`"content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`))
	}))
	t.Cleanup(srv.Close)

	llm, err := anthropic.New(anthropic.WithToken("test-key"), anthropic.WithBaseURL(srv.URL), anthropic.WithModel(model))
	require.NoError(t, err)
	return llm, requests
}

func TestFable52AndMythos52AreReleasesOfTheirOwn(t *testing.T) {
	t.Parallel()

	hi := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}
	for _, model := range []string{"claude-fable-5-2", "claude-mythos-5-2"} {
		for _, effort := range []llms.ReasoningEffort{
			llms.ReasoningLow, llms.ReasoningMedium, llms.ReasoningHigh, llms.ReasoningXHigh, llms.ReasoningMax,
		} {
			llm, requests := listedReleaseLLM(t, model)
			resp, err := llm.GenerateContent(t.Context(), hi,
				llms.WithReasoning(effort, 0), llms.WithTemperature(0.5), llms.WithMaxTokens(4096))
			require.NoError(t, err)

			require.Len(t, *requests, 1, "%s: the tables answer, so the vendor's model API is not asked", model)
			body := (*requests)[0]
			require.Contains(t, body, `"thinking":{"type":"adaptive","display":"summarized"}`, model)
			require.Contains(t, body, `"output_config":{"effort":"`+string(effort)+`"}`, model)
			require.NotContains(t, body, `"temperature"`, model)
			require.Empty(t, inheritWarnings(resp), "%s at %s", model, effort)
		}
	}
}

func TestTurningThinkingOffOnFable52AndMythos52IsRefusedBeforeTheNetwork(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"claude-fable-5-2", "claude-mythos-5-2"} {
		llm, requests := listedReleaseLLM(t, model)
		_, err := llm.GenerateContent(t.Context(),
			[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, llms.WithReasoningDisabled())
		var refused *reasoning.ErrReasoningOffUnsupported
		require.ErrorAs(t, err, &refused, model)
		require.Empty(t, *requests, "%s: refused before the network", model)
	}
}
