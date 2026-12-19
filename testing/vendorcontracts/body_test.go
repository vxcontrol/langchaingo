package vendorcontracts

import (
	"fmt"
	"slices"
	"strconv"
	"strings"
)

func knownEffortPaths() []string {
	return []string{
		"reasoning_effort", "reasoning.effort", "output_config.effort", "think",
		"generationConfig.thinkingConfig.thinkingLevel",
		"additionalModelRequestFields.output_config.effort", "additionalModelRequestFields.reasoning_effort",
		"additionalModelRequestFields.reasoningConfig.maxReasoningEffort",
		"additionalModelRequestFields.reasoning_config.effort", "additionalModelRequestFields.reasoning.effort",
	}
}

func knownBudgetPaths() []string {
	return []string{
		"thinking.budget_tokens", "thinking_budget", "generationConfig.thinkingConfig.thinkingBudget",
		"additionalModelRequestFields.thinking.budget_tokens", "reasoning.max_tokens",
	}
}

func knownOffForms() []offForm {
	return []offForm{
		{path: "reasoning_effort", value: "none"}, {path: "reasoning.effort", value: "none"},
		{path: "thinking.type", value: "disabled"}, {path: "thinking.type", value: "between_tools"},
		{path: "enable_thinking", value: "false"}, {path: "think", value: "false"},
		{path: "generationConfig.thinkingConfig.thinkingBudget", value: "0"},
		{path: "additionalModelRequestFields.thinking.type", value: "disabled"},
		{path: "additionalModelRequestFields.thinking.type", value: "between_tools"},
		{path: "additionalModelRequestFields.reasoning_effort", value: "none"},
		{path: "additionalModelRequestFields.reasoningConfig.type", value: "disabled"},
	}
}

func valueAt(body map[string]any, path string) (any, bool) {
	var current any = body
	for _, key := range strings.Split(path, ".") {
		fields, ok := current.(map[string]any)
		if !ok {
			return nil, false
		}
		if current, ok = fields[key]; !ok {
			return nil, false
		}
	}
	return current, current != nil
}

func textAt(body map[string]any, path string) string {
	value, ok := valueAt(body, path)
	if !ok {
		return ""
	}
	if number, ok := value.(float64); ok {
		return strconv.FormatFloat(number, 'g', -1, 64)
	}
	return fmt.Sprint(value)
}

func numberAt(body map[string]any, paths ...string) (float64, bool) {
	for _, path := range paths {
		if value, ok := valueAt(body, path); ok {
			number, ok := value.(float64)
			return number, ok
		}
	}
	return 0, false
}

func matches(body map[string]any, form offForm) bool {
	return strings.EqualFold(textAt(body, form.path), form.value)
}

func effortOnWire(body map[string]any) (path, level string) {
	for _, path := range knownEffortPaths() {
		level := strings.ToLower(textAt(body, path))
		if level != "" && level != "none" && level != "false" {
			return path, level
		}
	}
	return "", ""
}

func budgetOnWire(body map[string]any) (path string, tokens int) {
	for _, path := range knownBudgetPaths() {
		if number, ok := numberAt(body, path); ok && number != 0 {
			return path, int(number)
		}
	}
	return "", 0
}

const noThinkingField = "no thinking field"

func thinkingFields(body map[string]any) string {
	var found []string
	for _, path := range []string{
		"reasoning_effort", "reasoning", "thinking", "enable_thinking", "thinking_budget", "output_config.effort", "think",
		"chat_template_kwargs",
		"generationConfig.thinkingConfig", "additionalModelRequestFields",
	} {
		if value, ok := valueAt(body, path); ok {
			found = append(found, path+"="+jsonText(value))
		}
	}
	if len(found) == 0 {
		return noThinkingField
	}
	return strings.Join(found, ", ")
}

func samplingOnWire(body map[string]any) (temperature, topP *float64) {
	find := func(paths ...string) *float64 {
		if number, ok := numberAt(body, paths...); ok {
			return &number
		}
		return nil
	}
	return find("temperature", "generationConfig.temperature", "inferenceConfig.temperature", "options.temperature"),
		find("top_p", "generationConfig.topP", "inferenceConfig.topP", "options.top_p")
}

func stopOnWire(body map[string]any) []string {
	for _, path := range []string{
		"stop", "stop_sequences", "generationConfig.stopSequences", "inferenceConfig.stopSequences", "options.stop",
	} {
		switch value := mustValue(body, path).(type) {
		case string:
			return []string{value}
		case []any:
			words := make([]string, 0, len(value))
			for _, word := range value {
				words = append(words, fmt.Sprint(word))
			}
			return words
		}
	}
	return nil
}

func mustValue(body map[string]any, path string) any {
	value, _ := valueAt(body, path)
	return value
}

func choiceOnWire(body map[string]any) string {
	if textAt(body, "toolConfig.functionCallingConfig.mode") == "ANY" {
		if names, _ := mustValue(body, "toolConfig.functionCallingConfig.allowedFunctionNames").([]any); len(names) > 0 {
			return "named"
		}
		return "any"
	}
	if _, ok := valueAt(body, "toolConfig.toolChoice.any"); ok {
		return "any"
	}
	if _, ok := valueAt(body, "toolConfig.toolChoice.tool"); ok {
		return "named"
	}
	switch choice := body["tool_choice"].(type) {
	case string:
		if choice == "required" || choice == "any" {
			return "any"
		}
	case map[string]any:
		switch choice["type"] {
		case "any":
			return "any"
		case "tool", "function":
			return "named"
		}
	}
	return ""
}

func toolsOnWire(body map[string]any) bool {
	for _, path := range []string{"tools", "toolConfig.tools"} {
		if value, ok := valueAt(body, path); ok && strings.Contains(jsonText(value), `"`+toolName+`"`) {
			return true
		}
	}
	return false
}

func formatOnWire(body map[string]any) string {
	for _, path := range []string{
		"response_format.type", "text.format.type", "output_config.format.type", "output_format.type",
		"outputConfig.textFormat.type",
	} {
		if kind := textAt(body, path); kind != "" && kind != "text" {
			return kind
		}
	}
	for _, path := range []string{"generationConfig.responseJsonSchema", "generationConfig.responseSchema"} {
		if _, ok := valueAt(body, path); ok {
			return "json_schema"
		}
	}
	if textAt(body, "generationConfig.responseMimeType") == "application/json" {
		return "json_object"
	}
	switch format := body["format"].(type) {
	case string:
		if format == "json" {
			return "json_object"
		}
	case map[string]any:
		return "json_schema"
	}
	return ""
}

func limitsOnWire(body map[string]any) map[string]int {
	found := make(map[string]int)
	for _, path := range []string{
		"max_tokens", "max_completion_tokens", "max_output_tokens", "generationConfig.maxOutputTokens",
		"inferenceConfig.maxTokens", "options.num_predict",
	} {
		if number, ok := numberAt(body, path); ok {
			found[path] = int(number)
		}
	}
	return found
}

func pathsOf(value any, marker, path string) []string {
	var found []string
	switch v := value.(type) {
	case string:
		if strings.Contains(v, marker) {
			found = append(found, path)
		}
	case map[string]any:
		for key, field := range v {
			found = append(found, pathsOf(field, marker, strings.TrimPrefix(path+"."+key, "."))...)
		}
	case []any:
		for _, item := range v {
			found = append(found, pathsOf(item, marker, path+"[]")...)
		}
	}
	slices.Sort(found)
	return slices.Compact(found)
}
