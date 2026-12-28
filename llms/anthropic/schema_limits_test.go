package anthropic_test

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/anthropic"
)

func schemaWith(t *testing.T, optional, union int) llms.CallOption {
	t.Helper()

	fields, required := map[string]any{}, make([]string, 0, union)
	besidesDetails := optional - 1
	for i := range besidesDetails {
		fields[fmt.Sprintf("optional%d", i)] = map[string]any{"type": "string"}
	}
	for i := range union {
		name := fmt.Sprintf("union%d", i)
		fields[name] = map[string]any{"type": []string{"string", "null"}}
		required = append(required, name)
	}
	schema, err := json.Marshal(map[string]any{
		"type": "object", "additionalProperties": false, "required": []string{"answer"},
		"properties": map[string]any{
			"answer": map[string]any{"type": "string"},
			"details": map[string]any{
				"type": "object", "additionalProperties": false, "required": required, "properties": fields,
			},
		},
	})
	require.NoError(t, err)
	return llms.WithStructuredOutput(llms.StructuredOutputConfig{Name: "s", Schema: schema})
}

func askForSchema(t *testing.T, model string, opts ...llms.CallOption) (map[string]any, error) {
	t.Helper()

	var body map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			_ = json.NewDecoder(r.Body).Decode(&body)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"msg","type":"message","role":"assistant","model":"m",` +
			`"content":[{"type":"text","text":"{\"answer\":\"ok\"}"}],"stop_reason":"end_turn",` +
			`"usage":{"input_tokens":1,"output_tokens":1}}`))
	}))
	t.Cleanup(srv.Close)

	llm, err := anthropic.New(anthropic.WithToken("k"), anthropic.WithBaseURL(srv.URL), anthropic.WithModel(model))
	require.NoError(t, err)
	_, err = llm.GenerateContent(t.Context(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, opts...)
	return body, err
}

func TestASchemaAboveAnthropicsLimitsIsRefusedBeforeTheNetwork(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"claude-opus-5-5", "claude-haiku-4-5", "claude-fable-5-2"} {
		for _, tc := range []struct {
			optional, union int
			refusal         string
		}{
			{24, 0, ""},
			{25, 0, "25 optional properties, Anthropic takes at most 24"},
			{1, 16, ""},
			{1, 17, "17 union-typed properties, Anthropic takes at most 16"},
			{24, 16, ""},
		} {
			body, err := askForSchema(t, model, schemaWith(t, tc.optional, tc.union))
			if tc.refusal == "" {
				require.NoError(t, err, "%s with %d optional and %d union-typed", model, tc.optional, tc.union)
				config, _ := body["output_config"].(map[string]any)
				require.Contains(t, config, "format", "%s: %v", model, body)
				continue
			}
			require.ErrorIs(t, err, llms.ErrStructuredOutputConfig, model)
			require.ErrorContains(t, err, tc.refusal, model)
			require.Nil(t, body, "%s: refused before the network", model)
		}
	}
}

func TestAnthropicCountsNoSchemaPropertiesOnClaudeAfter55(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-6", "claude-opus-6", "claude-opus-latest"} {
		body, err := askForSchema(t, model, schemaWith(t, 25, 17))
		require.NoError(t, err, model)
		config, _ := body["output_config"].(map[string]any)
		require.Contains(t, config, "format", "%s: %v", model, body)
	}
}

func TestAnthropicsSchemaLimitsCountOnlyWhatTheDoorSendsAsStrict(t *testing.T) {
	t.Parallel()

	tool := llms.Tool{Type: "function", Function: &llms.FunctionDefinition{
		Name: "lookup", Strict: true, Parameters: map[string]any{
			"type": "object", "additionalProperties": false,
			"properties": map[string]any{"query": map[string]any{"type": []string{"string", "null"}}},
		},
	}}
	body, err := askForSchema(t, "claude-opus-5-5", schemaWith(t, 24, 16), llms.WithTools([]llms.Tool{tool}))
	require.NoError(t, err)
	tools, _ := body["tools"].([]any)
	require.Len(t, tools, 1)
	require.NotContains(t, tools[0], "strict", "a tool sent as strict has to join the count")
}

func TestAnthropicsSchemaLimitsAreNotAnotherVendorsRule(t *testing.T) {
	t.Parallel()

	body, err := askForSchema(t, "MiniMax-M3", schemaWith(t, 25, 17))
	require.NoError(t, err)
	config, _ := body["output_config"].(map[string]any)
	require.Contains(t, config, "format", "%v", body)
}
