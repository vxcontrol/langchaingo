package bedrock_test

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/bedrock"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

type claudePath struct {
	name   string
	answer string
	opts   []bedrock.Option
}

func (p claudePath) on(model string) []bedrock.Option {
	return append([]bedrock.Option{bedrock.WithModel(model)}, p.opts...)
}

var claudePaths = []claudePath{
	{"converse", converseSchemaAnswer, []bedrock.Option{bedrock.WithConverseAPI()}},
	{"legacy", legacySchemaAnswer, nil},
}

func TestAForcedChoiceOnFable52AndMythos52OnBedrockIsRefusedBeforeTheNetwork(t *testing.T) {
	t.Parallel()

	tools := llms.WithTools([]llms.Tool{{Type: "function", Function: &llms.FunctionDefinition{
		Name: "lookup", Parameters: map[string]any{"type": "object"},
	}}})
	for _, path := range claudePaths {
		for _, model := range []string{
			"us.anthropic.claude-fable-5-2", "global.anthropic.claude-mythos-5-2",
			"arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-fable-5-2",
		} {
			for _, choice := range []any{"required", llms.ToolChoice{
				Type: "function", Function: &llms.FunctionReference{Name: "lookup"},
			}} {
				llm, sent := legacyLLMCapturing(t, path.answer, path.on(model)...)
				_, err := llm.GenerateContent(t.Context(),
					[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, tools, llms.WithToolChoice(choice))
				var refused *reasoning.ErrForcedToolChoiceUnsupported
				require.ErrorAs(t, err, &refused, "%s %s with %v", path.name, model, choice)
				require.Empty(t, *sent, "%s %s: refused before the network", path.name, model)
			}
		}
	}
}

func TestFableAndMythosOnBedrockAreSentEveryEffortAWSListsForThem(t *testing.T) {
	t.Parallel()

	for _, path := range claudePaths {
		for _, model := range []string{
			"us.anthropic.claude-fable-5", "us.anthropic.claude-fable-5-1", "global.anthropic.claude-fable-5-2",
			"us.anthropic.claude-mythos-5", "us.anthropic.claude-mythos-5-1", "us.anthropic.claude-mythos-5-2",
		} {
			for _, effort := range []llms.ReasoningEffort{llms.ReasoningHigh, llms.ReasoningXHigh, llms.ReasoningMax} {
				resp, body := bedrockWarningsSending(t, path.answer, path.on(model), llms.WithReasoning(effort, 0))
				if fields, ok := body["additionalModelRequestFields"].(map[string]any); ok {
					body = fields
				}
				require.Equal(t, map[string]any{"effort": string(effort)}, body["output_config"], "%s %s", path.name, model)
				require.Empty(t, resp.Warnings, "%s %s at %s", path.name, model, effort)
			}
		}
	}
}

func TestTheNewestFableAndMythosOnBedrockAreSentTheSchema(t *testing.T) {
	t.Parallel()

	schema := llms.WithStructuredOutput(llms.StructuredOutputConfig{Name: "s", Schema: json.RawMessage(warnSchema)})
	for _, path := range claudePaths {
		for _, model := range []string{
			"us.anthropic.claude-fable-5-2", "global.anthropic.claude-mythos-5-2", "us.anthropic.claude-mythos-5-1",
		} {
			resp, body := bedrockWarningsSending(t, path.answer, path.on(model), schema)
			if path.name == "converse" {
				require.Contains(t, body["outputConfig"], "textFormat", model)
			} else {
				require.Contains(t, body["output_config"], "format", model)
			}
			require.Empty(t, resp.Warnings, "%s %s", path.name, model)
		}
	}
}
