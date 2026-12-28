package bedrock_test

import (
	"encoding/json"
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/bedrock"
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

func TestASchemaAboveBedrocksLimitsIsRefusedBeforeTheNetwork(t *testing.T) {
	t.Parallel()

	converse := []bedrock.Option{bedrock.WithConverseAPI()}
	for _, door := range []struct {
		model  string
		answer string
		opts   []bedrock.Option
	}{
		{"us.anthropic.claude-sonnet-5", converseSchemaAnswer, converse},
		{"us.anthropic.claude-sonnet-5", legacySchemaAnswer, nil},
		{"us.anthropic.claude-opus-5-5", legacySchemaAnswer, nil},
		{"openai.gpt-oss-120b-1:0", converseSchemaAnswer, converse},
		{"arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/a1b2c3d4e5f6", converseSchemaAnswer, converse},
	} {
		for _, tc := range []struct {
			optional, union int
			refusal         string
		}{
			{12, 0, ""},
			{13, 0, "13 optional properties, Amazon Bedrock takes at most 12"},
			{1, 16, ""},
			{1, 17, "17 union-typed properties, Amazon Bedrock takes at most 16"},
			{12, 16, ""},
		} {
			llm, sent := legacyLLMCapturing(t, door.answer, append([]bedrock.Option{bedrock.WithModel(door.model)}, door.opts...)...)
			_, err := llm.GenerateContent(t.Context(),
				[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, schemaWith(t, tc.optional, tc.union))
			if tc.refusal == "" {
				require.NoError(t, err, "%s with %d optional and %d union-typed", door.model, tc.optional, tc.union)
				require.Contains(t, *sent, "details", door.model)
				continue
			}
			require.ErrorIs(t, err, llms.ErrStructuredOutputConfig, door.model)
			require.ErrorContains(t, err, tc.refusal, door.model)
			require.Empty(t, *sent, "%s: refused before the network", door.model)
		}
	}
}

func TestBedrockCountsNoSchemaPropertiesOnClaudeAfter55(t *testing.T) {
	t.Parallel()

	converse := []bedrock.Option{bedrock.WithConverseAPI()}
	for _, model := range []string{
		"us.anthropic.claude-opus-5-6", "in.anthropic.claude-sonnet-5-6", "us.anthropic.claude-opus-6-v1:0",
		"arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-opus-5-6",
	} {
		for answer, opts := range map[string][]bedrock.Option{converseSchemaAnswer: converse, legacySchemaAnswer: nil} {
			llm, sent := legacyLLMCapturing(t, answer, append([]bedrock.Option{bedrock.WithModel(model)}, opts...)...)
			_, err := llm.GenerateContent(t.Context(),
				[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, schemaWith(t, 13, 17))
			require.NoError(t, err, model)
			require.Contains(t, *sent, "optional11", model)
		}
	}
}
