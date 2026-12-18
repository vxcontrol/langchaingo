package structuredoutput

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"

	"github.com/vxcontrol/langchaingo/llms"
)

// RequireClosedObjects verifies that every object node in the schema explicitly
// sets additionalProperties:false. Anthropic and Amazon Bedrock structured outputs
// reject an object schema that omits it (a ValidationException 400), and this is
// reliably detectable locally, so it is turned into a typed configuration error
// before the request is sent instead of an opaque provider 4xx. It wraps
// llms.ErrStructuredOutputConfig and does not otherwise constrain the schema.
func RequireClosedObjects(schema json.RawMessage) error {
	var node any
	if err := json.Unmarshal(schema, &node); err != nil {
		return fmt.Errorf("%w: %w", llms.ErrStructuredOutputConfig, err)
	}
	return requireClosed(node)
}

var (
	schemaGroupKeywords = []string{"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"}
	schemaValueKeywords = []string{
		"items", "prefixItems", "additionalProperties", "anyOf", "oneOf", "allOf",
		"not", "if", "then", "else", "contains", "propertyNames",
		"unevaluatedItems", "unevaluatedProperties",
	}
	closureExemptKeywords = []string{"not", "if", "then", "else", "propertyNames"}
)

func exemptFromClosure(keyword string) bool {
	return slices.Contains(closureExemptKeywords, keyword)
}

func requireClosed(node any) error {
	m, ok := node.(map[string]any)
	if !ok {
		return nil
	}
	// A node is an object schema when its type is "object" or it declares
	// properties. Such a node must close itself with additionalProperties:false.
	_, hasProps := m["properties"].(map[string]any)
	if declaresObject(m["type"]) || hasProps {
		if ap, ok := m["additionalProperties"].(bool); !ok || ap {
			return fmt.Errorf("%w: every object schema must explicitly set additionalProperties:false",
				llms.ErrStructuredOutputConfig)
		}
	}
	for _, key := range schemaGroupKeywords {
		if group, ok := m[key].(map[string]any); ok {
			for _, v := range group {
				if err := requireClosedValue(v); err != nil {
					return err
				}
			}
		}
	}
	for _, key := range schemaValueKeywords {
		if exemptFromClosure(key) {
			continue
		}
		if err := requireClosedValue(m[key]); err != nil {
			return err
		}
	}
	return nil
}

func requireClosedValue(v any) error {
	switch node := v.(type) {
	case map[string]any:
		return requireClosed(node)
	case []any:
		for _, item := range node {
			if err := requireClosedValue(item); err != nil {
				return err
			}
		}
	}
	return nil
}

func declaresObject(v any) bool {
	switch t := v.(type) {
	case string:
		return t == "object"
	case []any:
		for _, item := range t {
			if name, ok := item.(string); ok && name == "object" {
				return true
			}
		}
	}
	return false
}

type Limits struct {
	Vendor               string
	OptionalProperties   int
	UnionTypedProperties int
}

func RequireWithinLimits(schema json.RawMessage, limits Limits) error {
	var root map[string]any
	if err := json.Unmarshal(schema, &root); err != nil {
		return fmt.Errorf("%w: %w", llms.ErrStructuredOutputConfig, err)
	}
	count := propertyCount{root: root}
	count.add(root)
	exceeds := func(kind string, n, limit int) error {
		return fmt.Errorf("%w: the schema has %d %s properties, %s takes at most %d",
			llms.ErrStructuredOutputConfig, n, kind, limits.Vendor, limit)
	}
	switch {
	case count.optional > limits.OptionalProperties:
		return exceeds("optional", count.optional, limits.OptionalProperties)
	case count.unionTyped > limits.UnionTypedProperties:
		return exceeds("union-typed", count.unionTyped, limits.UnionTypedProperties)
	}
	return nil
}

type propertyCount struct {
	root                 map[string]any
	optional, unionTyped int
}

func (c *propertyCount) add(node any) {
	switch node := node.(type) {
	case []any:
		for _, item := range node {
			c.add(item)
		}
	case map[string]any:
		required, _ := node["required"].([]any)
		properties, _ := node["properties"].(map[string]any)
		for name, property := range properties {
			if !slices.Contains(required, any(name)) {
				c.optional++
			}
			if typedAsUnion(property) {
				c.unionTyped++
			}
			c.add(property)
		}
		for _, keyword := range []string{"items", "anyOf", "allOf"} {
			c.add(node[keyword])
		}
		c.add(c.takeDefinition(node["$ref"]))
	}
}

func typedAsUnion(property any) bool {
	schema, _ := property.(map[string]any)
	_, typeArray := schema["type"].([]any)
	_, anyOf := schema["anyOf"]
	return typeArray || anyOf
}

func (c *propertyCount) takeDefinition(ref any) any {
	pointer, _ := ref.(string)
	for _, group := range []string{"$defs", "definitions"} {
		if name, ok := strings.CutPrefix(pointer, "#/"+group+"/"); ok {
			definitions, _ := c.root[group].(map[string]any)
			definition := definitions[name]
			delete(definitions, name)
			return definition
		}
	}
	return nil
}
