package bedrock_test

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/aws/aws-sdk-go-v2/aws/protocol/eventstream"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/bedrock"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

func TestLegacyRefusalReachesTheCallerAsATypedError(t *testing.T) {
	t.Parallel()

	const resp = `{"id":"x","type":"message","role":"assistant","model":"m",` +
		`"content":[{"type":"text","text":"I can't help with that."}],` +
		`"stop_reason":"refusal",` +
		`"stop_details":{"category":"cyber","explanation":"content boundary"},` +
		`"usage":{"input_tokens":11,"output_tokens":7,"cache_creation_input_tokens":3,"cache_read_input_tokens":5}}`

	llm, _ := legacyLLMCapturing(t, resp, bedrock.WithModel(claudeBudgetModel))
	got, err := llm.GenerateContent(context.Background(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")})

	var refusal *llms.ErrModelRefusal
	require.ErrorAs(t, err, &refusal)
	assert.Equal(t, "I can't help with that.", refusal.Message)
	assert.Equal(t, "cyber", refusal.Category, "stop_details must survive the door")
	assert.Equal(t, "content boundary", refusal.Explanation)
	assert.Equal(t, 11, refusal.InputTokens)
	assert.Equal(t, 7, refusal.OutputTokens)
	assert.Equal(t, 3, refusal.CacheCreationInputTokens)
	assert.Equal(t, 5, refusal.CacheReadInputTokens)

	require.NotNil(t, got, "the response travels with the error so usage survives")
}

func TestLegacyStreamRefusalIsNotMistakenForAnAnswer(t *testing.T) {
	t.Parallel()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "application/vnd.amazon.eventstream")
		enc := eventstream.NewEncoder()

		writeLegacyChunk(t, w, enc, `{"type":"message_start","message":{"id":"x","type":"message",`+
			`"role":"assistant","model":"m","content":[],"stop_reason":null,`+
			`"usage":{"input_tokens":11,"output_tokens":1}}}`)
		writeLegacyChunk(t, w, enc, `{"type":"content_block_delta","index":0,`+
			`"delta":{"type":"text_delta","text":"I can't help with that."}}`)
		writeLegacyChunk(t, w, enc, `{"type":"message_delta","delta":{"stop_reason":"refusal"},`+
			`"usage":{"output_tokens":7}}`)
	}))
	t.Cleanup(srv.Close)

	llm := bedrockLLMAgainst(t, srv, bedrock.WithModel("anthropic.claude-sonnet-4-5-20250929-v1:0"))

	got, err := llm.GenerateContent(context.Background(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
		llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))

	var refusal *llms.ErrModelRefusal
	require.ErrorAs(t, err, &refusal, "a streamed refusal must not look like a normal answer")
	assert.Equal(t, "I can't help with that.", refusal.Message)
	assert.Equal(t, 11, refusal.InputTokens)
	assert.Equal(t, 7, refusal.OutputTokens)

	require.NotNil(t, got, "the response travels with the error so usage survives")
	require.Len(t, got.Choices, 1)
	assert.Equal(t, "refusal", got.Choices[0].StopReason)
}

func TestAClaudeRefusalOnConverseIsATypedError(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		name, model, stopReason string
		refusal                 *llms.ErrModelRefusal
	}{
		{"Claude 5.6 declines", "us.anthropic.claude-opus-5-6", "content_filtered", &llms.ErrModelRefusal{
			Provider: "bedrock", Message: "Here is", Category: "cyber", Explanation: "content boundary",
			InputTokens: 11, OutputTokens: 7, CacheCreationInputTokens: 3, CacheReadInputTokens: 5,
		}},
		{"Claude 4.5 declines and names no category", claudeBudgetModel, "content_filtered", &llms.ErrModelRefusal{
			Provider: "bedrock", Message: "Here is",
			InputTokens: 11, OutputTokens: 7, CacheCreationInputTokens: 3, CacheReadInputTokens: 5,
		}},
		{"a guardrail intervenes", "us.anthropic.claude-opus-5-6", "guardrail_intervened", nil},
		{"another vendor filters its answer", "us.amazon.nova-pro-v1:0", "content_filtered", nil},
	} {
		for name, options := range map[string][]llms.CallOption{
			"whole": nil, "streamed": {llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil })},
		} {
			t.Run(tc.name+", "+name, func(t *testing.T) {
				t.Parallel()

				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					body, _ := io.ReadAll(r.Body)
					details := ""
					if strings.Contains(string(body), `"additionalModelResponseFieldPaths":["/stop_details"]`) {
						details = `,"additionalModelResponseFields":{"stop_details":` +
							`{"type":"refusal","category":"cyber","explanation":"content boundary"}}`
					}
					stop := `"stopReason":"` + tc.stopReason + `"` + details
					const usage = `"usage":{"inputTokens":11,"outputTokens":7,"totalTokens":26,"cacheReadInputTokens":5,"cacheWriteInputTokens":3}`
					if options == nil {
						w.Header().Set("Content-Type", "application/json")
						_, _ = io.WriteString(w, `{"output":{"message":{"role":"assistant","content":[{"text":"Here is"}]}},`+stop+","+usage+"}")
						return
					}
					w.Header().Set("Content-Type", "application/vnd.amazon.eventstream")
					enc := eventstream.NewEncoder()
					writeConverseEvent(t, w, enc, "messageStart", `{"role":"assistant"}`)
					writeConverseEvent(t, w, enc, "contentBlockDelta", `{"contentBlockIndex":0,"delta":{"text":"Here is"}}`)
					writeConverseEvent(t, w, enc, "messageStop", "{"+stop+"}")
					writeConverseEvent(t, w, enc, "metadata", "{"+usage+"}")
				}))
				t.Cleanup(srv.Close)

				resp, err := bedrockLLMAgainst(t, srv, bedrock.WithModel(tc.model), bedrock.WithConverseAPI()).
					GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, options...)

				if tc.refusal == nil {
					require.NoError(t, err)
				} else {
					var refusal *llms.ErrModelRefusal
					require.ErrorAs(t, err, &refusal)
					require.Equal(t, tc.refusal, refusal)
				}
				require.Equal(t, "Here is", resp.Choices[0].Content)
				require.Equal(t, tc.stopReason, resp.Choices[0].StopReason)
			})
		}
	}
}
