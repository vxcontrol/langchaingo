package bedrockclient

import (
	"bytes"
	"cmp"
	"encoding/json"
	"errors"
	"reflect"
	"slices"
	"strings"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/document"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
	"github.com/vxcontrol/langchaingo/llms/structuredoutput"
)

const providerBedrock = "bedrock"

func isSmithyValidObject(value any) bool {
	if value == nil {
		return true
	}
	switch value.(type) {
	case json.Marshaler, json.Number:
		return false
	}

	v := reflect.ValueOf(value)
	t := reflect.TypeOf(value)

	if isSimpleType(t) {
		return true
	}

	if t.Kind() == reflect.Ptr {
		if v.IsNil() {
			return true
		}
		return isSmithyValidObject(v.Elem().Interface())
	}

	if t.Kind() == reflect.Struct {
		for i := 0; i < t.NumField(); i++ {
			field := t.Field(i)

			if !field.IsExported() {
				continue
			}

			if _, hasTag := field.Tag.Lookup("document"); !hasTag {
				return false
			}

			fieldValue := v.Field(i).Interface()
			if !isSmithyValidObject(fieldValue) {
				return false
			}
		}
		return true
	}

	if t.Kind() == reflect.Slice {
		for i := 0; i < v.Len(); i++ {
			elementValue := v.Index(i).Interface()
			if !isSmithyValidObject(elementValue) {
				return false
			}
		}
		return true
	}

	if t.Kind() == reflect.Map {
		for _, key := range v.MapKeys() {
			// Check key validity
			if !isSmithyValidObject(key.Interface()) {
				return false
			}
			// Check value validity
			mapValue := v.MapIndex(key).Interface()
			if !isSmithyValidObject(mapValue) {
				return false
			}
		}
		return true
	}

	return false
}

func isSimpleType(t reflect.Type) bool {
	switch t.Kind() {
	case reflect.Bool,
		reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr,
		reflect.Float32, reflect.Float64,
		reflect.Complex64, reflect.Complex128,
		reflect.String:
		return true
	default:
		return false
	}
}

var schemaLimits = structuredoutput.Limits{Vendor: "Amazon Bedrock", OptionalProperties: 12, UnionTypedProperties: 16}

func modelNamedByID(modelID string) (string, bool) {
	if !strings.HasPrefix(modelID, "arn:") {
		return modelID, true
	}
	parts := strings.SplitN(modelID, ":", 6)
	if len(parts) < 6 {
		return "", false
	}
	kind, model, _ := strings.Cut(parts[5], "/")
	if kind == "foundation-model" || kind == "inference-profile" {
		return model, true
	}
	return "", false
}

// applyConverseStructuredOutput sets the native Converse OutputConfig.TextFormat
// from a per-call schema.
func applyConverseStructuredOutput(input *ConverseInput, converseInput *bedrockruntime.ConverseInput) error {
	so := input.StructuredOutput
	if so == nil {
		return nil
	}
	model, named := modelNamedByID(input.ModelID)
	if named && isAnthropicModelID(model) && !reasoning.ClaudeSupportsStructuredOutputOnBedrock(model) {
		if err := refuseStructuredOutput(input.Warnings, input.ModelID, so, bedrockClaudeStructuredOutputReason); err != nil {
			return err
		}
	}
	if named && !isAnthropicModelID(model) && !reasoning.BedrockSupportsStructuredOutput(model) {
		if err := refuseStructuredOutput(input.Warnings, input.ModelID, so, bedrockModelCardStructuredOutputReason); err != nil {
			return err
		}
	}
	// Bedrock rejects an object schema that omits additionalProperties:false;
	// surface that documented, locally-detectable requirement as a typed error.
	if err := structuredoutput.RequireClosedObjects(so.Schema); err != nil {
		return err
	}
	if reasoning.ClaudeGrammarHoldsSchema(model) {
		if err := structuredoutput.RequireWithinLimits(so.Schema, schemaLimits); err != nil {
			return err
		}
	}
	if named && reasoning.BedrockStructuredOutputNeedsStrict(model) {
		if input.StreamingFunc != nil && reasoning.BedrockSchemaOnNonStreamingOnly(model) {
			if err := refuseStructuredOutput(input.Warnings, input.ModelID, so, bedrockStreamedSchemaReason); err != nil {
				return err
			}
		}
		fields := converseAdditionalFields(converseInput)
		if fields == nil {
			fields = map[string]any{}
		}
		fields["text"] = map[string]any{"format": map[string]any{"strict": true}}
		converseInput.AdditionalModelRequestFields = document.NewLazyDocument(fields)
	}
	converseInput.OutputConfig = &types.OutputConfig{
		TextFormat: &types.OutputFormat{
			Type: types.OutputFormatTypeJsonSchema,
			Structure: &types.OutputFormatStructureMemberJsonSchema{
				Value: types.JsonSchemaDefinition{
					Schema:      aws.String(string(so.Schema)),
					Name:        ptrStringOrNil(so.Name),
					Description: ptrStringOrNil(so.Description),
				},
			},
		},
	}
	return nil
}

func refuseStructuredOutput(warn *llms.Warnings, modelID string, so *llms.StructuredOutputConfig, reason string) error {
	refusal := &llms.ErrStructuredOutputUnsupported{Provider: providerBedrock, Model: modelID, Reason: reason}
	asked := cmp.Or(so.Name, "a JSON Schema")
	if warn.KeepRefusal(modelID, "WithStructuredOutput", asked, asked, refusal) {
		return refusal
	}
	return nil
}

const (
	bedrockClaudeStructuredOutputReason    = "Amazon Bedrock serves structured output for this Claude model on neither API"
	bedrockModelCardStructuredOutputReason = "the model's Amazon Bedrock model card does not list structured outputs"
	bedrockStreamedSchemaReason            = "the model's Amazon Bedrock model card documents a schema on non-streaming calls only"
)

// applyAnthropicStructuredOutput folds a per-call schema into the legacy Anthropic
// output_config.format, preserving any effort already set.
func applyAnthropicStructuredOutput(
	input *anthropicTextGenerationInput, modelID string, so *llms.StructuredOutputConfig, warn *llms.Warnings,
) error {
	if so == nil {
		return nil
	}
	if !reasoning.ClaudeSupportsStructuredOutputOnBedrock(modelID) {
		if err := refuseStructuredOutput(warn, modelID, so, bedrockClaudeStructuredOutputReason); err != nil {
			return err
		}
	}
	// Bedrock rejects an object schema that omits additionalProperties:false;
	// surface that documented, locally-detectable requirement as a typed error.
	if err := structuredoutput.RequireClosedObjects(so.Schema); err != nil {
		return err
	}
	if reasoning.ClaudeGrammarHoldsSchema(modelID) {
		if err := structuredoutput.RequireWithinLimits(so.Schema, schemaLimits); err != nil {
			return err
		}
	}
	if input.OutputConfig == nil {
		input.OutputConfig = &anthropicOutputConfig{}
	}
	input.OutputConfig.Format = &anthropicOutputFormat{
		Type:   "json_schema",
		Schema: so.Schema,
	}
	return nil
}

// validateConverseStructuredOutput validates the Converse response against a
// per-call schema, using the shared normal-final matrix.
func validateConverseStructuredOutput(input *ConverseInput, resp *llms.ContentResponse) error {
	return validateStructuredResponse(input.StructuredOutput, input.ModelID, resp)
}

var errSchemaMissed = errors.New("the model ended the answer without matching the schema")

// validateStructuredResponse validates the final text of each normal-final turn
// (end_turn / stop_sequence) against the original schema, and fails a turn the
// vendor itself ended for not matching it. tool_use, max_tokens,
// guardrail_intervened, content_filtered and unknown reasons are intermediate or
// aborted and are not validated as final JSON. Shared by the Converse and legacy
// Anthropic paths, which use the same stop-reason vocabulary.
func validateStructuredResponse(so *llms.StructuredOutputConfig, model string, resp *llms.ContentResponse) error {
	if so == nil || resp == nil || len(resp.Choices) == 0 {
		return nil
	}
	for i, choice := range resp.Choices {
		switch choice.StopReason {
		case string(types.StopReasonEndTurn), string(types.StopReasonStopSequence):
		case string(types.StopReasonMalformedModelOutput), "schema_enforcement_failed":
			return &llms.ErrStructuredOutputValidation{
				Provider: providerBedrock, Model: model, Choice: i, StopReason: choice.StopReason, Cause: errSchemaMissed,
			}
		default:
			continue
		}
		if !reasoning.ClaudeGrammarHoldsSchema(model) {
			choice.Content = lastText(choice)
		}
		if err := structuredoutput.Validate(so.Schema, providerBedrock, model, i, choice.StopReason, choice.Content); err != nil {
			return err
		}
	}
	return nil
}

func lastText(choice *llms.ContentChoice) string {
	for _, part := range slices.Backward(choice.Parts) {
		if text, ok := part.(llms.TextContent); ok && text.Text != "" {
			return text.Text
		}
	}
	return choice.Content
}

func decodeExactNumbers(payload []byte, into any) error {
	decoder := json.NewDecoder(bytes.NewReader(payload))
	decoder.UseNumber()
	return decoder.Decode(into)
}
