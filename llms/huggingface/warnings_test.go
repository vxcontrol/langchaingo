package huggingface

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
)

func generateForWarnings(t *testing.T, messages []llms.MessageContent, call ...llms.CallOption) *llms.ContentResponse {
	t.Helper()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"choices":[{"message":{"content":"hi"},"finish_reason":"stop"}]}`)
	}))
	t.Cleanup(srv.Close)

	llm, err := New(WithToken("t"), WithURL(srv.URL), WithModel("Qwen/Qwen3-32B"))
	require.NoError(t, err)

	resp, err := llm.GenerateContent(context.Background(), messages, call...)
	require.NoError(t, err)
	return resp
}

func TestACallTheVendorRefusesStillSaysWhatTheDoorChanged(t *testing.T) {
	t.Parallel()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		_, _ = io.WriteString(w, `{"error":{"message":"no such field"}}`)
	}))
	t.Cleanup(srv.Close)
	llm, err := New(WithToken("t"), WithURL(srv.URL), WithModel("Qwen/Qwen3-32B"))
	require.NoError(t, err)

	resp, err := llm.GenerateContent(t.Context(), oneMessage(), llms.WithTopK(5))

	require.ErrorContains(t, err, "no such field")
	require.Nil(t, resp)
	require.Equal(t, "5", hfWarningsByOption(llms.WarningsOf(err))["WithTopK"].Asked)
}

func hfWarningsByOption(warnings []llms.Warning) map[string]llms.Warning {
	byOption := make(map[string]llms.Warning, len(warnings))
	for _, w := range warnings {
		byOption[w.Option] = w
	}
	return byOption
}

func oneMessage() []llms.MessageContent {
	return []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}
}

func TestEveryOptionWithNoFieldOnThisDoorIsReported(t *testing.T) {
	t.Parallel()

	resp := generateForWarnings(t, oneMessage(),
		llms.WithMaxLength(100), llms.WithTopK(5), llms.WithMinLength(2),
		llms.WithN(2), llms.WithCandidateCount(3), llms.WithTopLogProbs(4),
		llms.WithMinP(0.1), llms.WithRepetitionPenalty(1.1),
		llms.WithFrequencyPenalty(0.5), llms.WithPresencePenalty(0.25),
		llms.WithLogProbs(true), llms.WithStopWords([]string{"STOP"}),
		llms.WithJSONMode(),
	)

	got := hfWarningsByOption(resp.Warnings)
	for option, asked := range map[string]string{
		"WithMaxLength": "100", "WithTopK": "5", "WithMinLength": "2",
		"WithN": "2", "WithCandidateCount": "3", "WithTopLogProbs": "4",
		"WithMinP": "0.1", "WithRepetitionPenalty": "1.1",
		"WithFrequencyPenalty": "0.5", "WithPresencePenalty": "0.25",
		"WithLogProbs": "true", "WithStopWords": "1 words", "WithJSONMode": "true",
	} {
		w, ok := got[option]
		require.True(t, ok, "no %s warning in %v", option, resp.Warnings)
		require.Equal(t, llms.WarningDrop, w.Kind)
		require.Equal(t, asked, w.Asked)
		require.Equal(t, "Qwen/Qwen3-32B", w.Model)
	}
}

func TestTheMessagesThisDoorLeavesBehindAreReported(t *testing.T) {
	t.Parallel()

	resp := generateForWarnings(t, []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeSystem, "be brief"),
		llms.TextParts(llms.ChatMessageTypeHuman, "hi", "and again"),
	})

	w, ok := hfWarningsByOption(resp.Warnings)["messages"]
	require.True(t, ok, "no messages warning in %v", resp.Warnings)
	require.Equal(t, llms.WarningClamp, w.Kind)
	require.Equal(t, "3 parts", w.Asked)
	require.Equal(t, "1 part", w.Sent)
}

func TestAPlainHuggingFaceCallCarriesNoWarnings(t *testing.T) {
	t.Parallel()

	resp := generateForWarnings(t, oneMessage(), llms.WithTemperature(0.2))
	require.Empty(t, resp.Warnings)
}

func TestAThinkingTokenBudgetHasNoFieldOnThisDoor(t *testing.T) {
	t.Parallel()

	resp := generateForWarnings(t, oneMessage(),
		llms.WithMaxLength(8192), llms.WithReasoning(llms.ReasoningHigh, 4096))

	w, ok := hfWarningsByOption(resp.Warnings)["WithReasoning"]
	require.True(t, ok, "no reasoning warning in %v", resp.Warnings)
	require.Equal(t, llms.WarningDrop, w.Kind)
	require.Equal(t, "4096 tokens", w.Asked)
}

func TestExtraBodyThisDoorCannotMergeIsReported(t *testing.T) {
	t.Parallel()

	resp := generateForWarnings(t, oneMessage(), llms.WithExtraBody(map[string]any{"enable_thinking": false, "chat_template_kwargs": map[string]any{}}))

	w, ok := hfWarningsByOption(resp.Warnings)["WithExtraBody"]
	require.True(t, ok, "no extra-body warning in %v", resp.Warnings)
	require.Equal(t, llms.WarningDrop, w.Kind)
	require.Equal(t, "chat_template_kwargs, enable_thinking", w.Asked)
}

func TestTheHuggingFaceDoorReportsEachOptionOnce(t *testing.T) {
	t.Parallel()

	resp := generateForWarnings(t,
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
		llms.WithLogProbs(true), llms.WithMinP(0.05), llms.WithTopK(40),
		llms.WithN(2), llms.WithCandidateCount(3), llms.WithTopLogProbs(5),
		llms.WithMinLength(10), llms.WithMaxLength(20), llms.WithJSONMode(),
		llms.WithFunctions([]llms.FunctionDefinition{{Name: "now"}}))

	seen := make(map[string]int, len(resp.Warnings))
	for _, w := range resp.Warnings {
		seen[w.Option]++
	}
	for option, count := range seen {
		require.Equal(t, 1, count, "%s reported %d times: %v", option, count, resp.Warnings)
	}
	require.Contains(t, seen, "WithLogProbs", "the door builds no logprobs field")
	require.Contains(t, seen, "WithFunctions", "the door builds no tools field")
}

func TestABudgetWithoutAnEffortIsReportedAsTheEffortItBecame(t *testing.T) {
	t.Parallel()

	resp := generateForWarnings(t, oneMessage(), llms.WithMaxTokens(4096), llms.WithReasoning(llms.ReasoningNone, 800))

	w, ok := hfWarningsByOption(resp.Warnings)["WithReasoning"]
	require.True(t, ok)
	require.Equal(t, llms.WarningSubstitute, w.Kind, "an effort went out, so nothing was dropped")
	require.Equal(t, "800 tokens", w.Asked)
	require.Equal(t, "low", w.Sent)
}

func TestTheExtraBodyDropNamesTheDoorsOwnReason(t *testing.T) {
	t.Parallel()

	resp := generateForWarnings(t, oneMessage(), llms.WithExtraBody(map[string]any{"enable_thinking": false}))

	w, ok := hfWarningsByOption(resp.Warnings)["WithExtraBody"]
	require.True(t, ok)
	require.Equal(t, "the door does not forward extra body fields", w.Reason, "this door marshals its own payload")
}

func TestAToolChoiceIsReportedAsOnEveryDoorThatSendsNoTools(t *testing.T) {
	t.Parallel()

	tools := llms.WithTools([]llms.Tool{{Type: "function", Function: &llms.FunctionDefinition{Name: "lookup"}}})
	named := llms.ToolChoice{Type: "function", Function: &llms.FunctionReference{Name: "lookup"}}
	for _, tc := range []struct {
		choice any
		asked  string
	}{
		{"required", "any"},
		{named, "lookup"},
	} {
		for _, call := range [][]llms.CallOption{
			{llms.WithToolChoice(tc.choice)},
			{llms.WithToolChoice(tc.choice), tools},
		} {
			w, ok := hfWarningsByOption(generateForWarnings(t, oneMessage(), call...).Warnings)["WithToolChoice"]
			require.True(t, ok, "%v", tc.choice)
			require.Equal(t, llms.Warning{
				Kind: llms.WarningDrop, Option: "WithToolChoice", Model: "Qwen/Qwen3-32B",
				Asked: tc.asked, Reason: "the request carries no tools to choose from",
			}, w)
		}
	}

	for _, choice := range []any{"auto", "none"} {
		resp := generateForWarnings(t, oneMessage(), llms.WithToolChoice(choice))
		require.Empty(t, resp.Warnings, "%v: nothing to choose from changes nothing", choice)
	}
}
