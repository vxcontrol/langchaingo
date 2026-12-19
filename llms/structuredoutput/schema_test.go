package structuredoutput_test

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/structuredoutput"
)

func TestRequireClosedObjects(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name    string
		schema  string
		wantErr bool
	}{
		{"closed root object", `{"type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false}`, false},
		{"root object missing additionalProperties", `{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}`, true},
		{"root object additionalProperties true", `{"type":"object","properties":{"a":{"type":"string"}},"additionalProperties":true}`, true},
		{"empty object without additionalProperties", `{"type":"object"}`, true},
		{"nested object missing additionalProperties", `{"type":"object","properties":{"a":{"type":"object","properties":{"b":{"type":"string"}}}},"additionalProperties":false}`, true},
		{"nested object closed", `{"type":"object","properties":{"a":{"type":"object","properties":{"b":{"type":"string"}},"additionalProperties":false}},"additionalProperties":false}`, false},
		{"object inside array items", `{"type":"array","items":{"type":"object","properties":{"a":{"type":"string"}}}}`, true},
		{"non-object schema is fine", `{"type":"string"}`, false},
		{"array of strings is fine", `{"type":"array","items":{"type":"string"}}`, false},
		{"union type naming object", `{"type":["object","null"]}`, true},
		{"union type naming object, closed", `{"type":["object","null"],"additionalProperties":false}`, false},
		{"union type without object is fine", `{"type":["string","null"]}`, false},
		{"object under prefixItems", `{"type":"array","prefixItems":[{"type":"object","properties":{"a":{"type":"string"}}}],"items":false}`, true},
		{"object under prefixItems, closed", `{"type":"array","prefixItems":[{"type":"object","properties":{"a":{"type":"string"}},"additionalProperties":false}],"items":false}`, false},
		{"object under tuple-form items", `{"type":"array","items":[{"type":"object","properties":{"a":{"type":"string"}}}]}`, true},
		{"object under patternProperties", `{"type":"object","additionalProperties":false,"patternProperties":{"^k":{"type":"object","properties":{"a":{"type":"string"}}}}}`, true},
		{"object under patternProperties, closed", `{"type":"object","additionalProperties":false,"patternProperties":{"^k":{"type":"object","properties":{"a":{"type":"string"}},"additionalProperties":false}}}`, false},
		{"object under a schema-valued additionalProperties", `{"additionalProperties":{"type":"object","properties":{"a":{"type":"string"}}}}`, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			err := structuredoutput.RequireClosedObjects(json.RawMessage(tc.schema))
			if tc.wantErr != (err != nil) {
				t.Fatalf("RequireClosedObjects error = %v, wantErr = %v", err, tc.wantErr)
			}
			if tc.wantErr && !errors.Is(err, llms.ErrStructuredOutputConfig) {
				t.Errorf("error must wrap ErrStructuredOutputConfig, got %v", err)
			}
		})
	}
}

func TestRequireClosedObjectsReachesEveryKeywordThatHoldsASchema(t *testing.T) {
	t.Parallel()

	open := `{"type":"object","properties":{"x":{"type":"string"}}}`

	for _, keyword := range []string{
		"contains", "unevaluatedItems", "unevaluatedProperties",
	} {
		t.Run(keyword, func(t *testing.T) {
			t.Parallel()
			schema := []byte(`{"type":"object","additionalProperties":false,"properties":{},"` +
				keyword + `":` + open + `}`)
			if err := structuredoutput.RequireClosedObjects(schema); err == nil {
				t.Fatalf("an object under %q is still an object schema and must be closed", keyword)
			}
		})
	}

	t.Run("dependentSchemas", func(t *testing.T) {
		t.Parallel()
		schema := []byte(`{"type":"object","additionalProperties":false,"properties":{},` +
			`"dependentSchemas":{"x":` + open + `}}`)
		if err := structuredoutput.RequireClosedObjects(schema); err == nil {
			t.Fatal("an object under dependentSchemas must be closed too")
		}
	})
}

func TestAConditionalSchemaIsNotAskedToCloseItsCondition(t *testing.T) {
	t.Parallel()

	for _, keyword := range []string{"not", "if", "then", "else", "propertyNames"} {
		t.Run(keyword, func(t *testing.T) {
			t.Parallel()

			schema := []byte(`{"type":"object","additionalProperties":false,` +
				`"properties":{"kind":{"type":"string"}},"` + keyword +
				`":{"type":"object","properties":{"kind":{"const":"a"}}}}`)
			if err := structuredoutput.RequireClosedObjects(schema); err != nil {
				t.Fatalf("closing a subschema under %q rewrites what the schema accepts: %v", keyword, err)
			}
		})
	}
}

func TestClosingAConditionRewritesWhatTheSchemaAccepts(t *testing.T) {
	t.Parallel()

	base := `{"type":"object","additionalProperties":false,` +
		`"properties":{"kind":{"type":"string"},"x":{"type":"string"},"y":{"type":"string"}},`

	t.Run("a closed if stops matching what the condition was written for", func(t *testing.T) {
		t.Parallel()
		instance := `{"kind":"a","y":"present"}` // matches the condition, missing the required x

		open := mustCompile(t, base+`"if":{"properties":{"kind":{"const":"a"}}},"then":{"required":["x"]}}`)
		if err := open.ValidateText(instance); err == nil {
			t.Fatal("the condition holds, so the missing x must be rejected")
		}

		closed := mustCompile(t, base+
			`"if":{"properties":{"kind":{"const":"a"}},"additionalProperties":false},"then":{"required":["x"]}}`)
		if err := closed.ValidateText(instance); err != nil {
			t.Fatalf("unexpected: %v", err)
		}
	})

	t.Run("a closed then forbids what the root allows", func(t *testing.T) {
		t.Parallel()
		instance := `{"kind":"a","x":"present","y":"allowed by the root"}`

		open := mustCompile(t, base+`"if":{"properties":{"kind":{"const":"a"}}},`+
			`"then":{"type":"object","properties":{"x":{"type":"string"}},"required":["x"]}}`)
		if err := open.ValidateText(instance); err != nil {
			t.Fatalf("the instance satisfies the schema: %v", err)
		}

		closed := mustCompile(t, base+`"if":{"properties":{"kind":{"const":"a"}}},`+
			`"then":{"type":"object","additionalProperties":false,`+
			`"properties":{"x":{"type":"string"}},"required":["x"]}}`)
		if err := closed.ValidateText(instance); err == nil {
			t.Fatal("closing then rejected an instance the root allows")
		}
	})

	t.Run("a closed not narrows what is excluded", func(t *testing.T) {
		t.Parallel()
		instance := `{"kind":"forbidden","y":"v"}`

		open := mustCompile(t, base+`"not":{"properties":{"kind":{"const":"forbidden"}}}}`)
		if err := open.ValidateText(instance); err == nil {
			t.Fatal("the excluded shape must be rejected")
		}

		closed := mustCompile(t, base+`"not":{"additionalProperties":false,`+
			`"properties":{"kind":{"const":"forbidden"}}}}`)
		if err := closed.ValidateText(instance); err != nil {
			t.Fatalf("unexpected: %v", err)
		}
	})
}

func TestRequireWithinLimitsCountsWhatTheVendorsDocument(t *testing.T) {
	t.Parallel()

	const closed = `"type":"object","additionalProperties":false`
	for _, tc := range []struct {
		name            string
		schema          string
		optional, union int
	}{
		{"a property missing from required", `{` + closed + `,"properties":{"a":{"type":"string"},"b":{"type":"string"}},"required":["a"]}`, 1, 0},
		{"a default keeps a property optional", `{` + closed + `,"properties":{"a":{"type":"string","default":"x"}}}`, 1, 0},
		{
			"an optional object and its own optional properties",
			`{` + closed + `,"properties":{"a":{` + closed + `,"properties":{"b":{"type":"string"},"c":{"type":"string"}},"required":["b"]}}}`, 2, 0,
		},
		{"a type array", `{` + closed + `,"properties":{"a":{"type":["string","null"]}},"required":["a"]}`, 0, 1},
		{"anyOf", `{` + closed + `,"properties":{"a":{"anyOf":[{"type":"string"},{"type":"null"}]}},"required":["a"]}`, 0, 1},
		{"an optional union counts on both sides", `{` + closed + `,"properties":{"a":{"type":["string","null"]}}}`, 1, 1},
		{"a union that types no property", `{"anyOf":[{` + closed + `,"properties":{}},{"type":"null"}]}`, 0, 0},
		{
			"a union of array items types no property",
			`{` + closed + `,"properties":{"a":{"type":"array","items":{"type":["string","null"]}}},"required":["a"]}`, 0, 0,
		},
		{
			"every variant of the objects in an array",
			`{` + closed + `,"properties":{"nodes":{"type":"array","items":{"anyOf":[` +
				`{` + closed + `,"properties":{"host":{"type":["string","null"]},"port":{"type":["integer","null"]}},"required":["host","port"]},` +
				`{` + closed + `,"properties":{"user":{"type":["string","null"]},"note":{"type":"string"}},"required":["user"]}]}}},"required":["nodes"]}`,
			1, 3,
		},
		{"allOf", `{` + closed + `,"properties":{},"allOf":[{` + closed + `,"properties":{"a":{"type":"string"}}}]}`, 1, 0},
		{
			"a definition once, however often it is referenced",
			`{` + closed + `,"$defs":{"address":{` + closed + `,"properties":{"city":{"type":"string"},"zip":{"type":["string","null"]}}}},` +
				`"properties":{"home":{"$ref":"#/$defs/address"},"work":{"$ref":"#/$defs/address"}},"required":["home","work"]}`, 2, 1,
		},
		{
			"a root that is a reference",
			`{"$ref":"#/definitions/root","definitions":{"root":{` + closed + `,"properties":{"a":{"type":"string"}}}}}`, 1, 0,
		},
		{
			"a definition that refers to itself",
			`{"$ref":"#/$defs/node","$defs":{"node":{` + closed + `,"properties":{"next":{"$ref":"#/$defs/node"}}}}}`, 1, 0,
		},
		{
			"a definition whose name is escaped in the pointer",
			`{` + closed + `,"$defs":{"a/b~c":{` + closed + `,"properties":{"x":{"type":"string"}}}},"properties":{"y":{"$ref":"#/$defs/a~1b~0c"}},"required":["y"]}`, 1, 0,
		},
		{
			"a union behind a chain of references",
			`{` + closed + `,"$defs":{"maybe":{"type":["string","null"]},"alias":{"$ref":"#/$defs/maybe"}},` +
				`"properties":{"a":{"$ref":"#/$defs/maybe"},"b":{"$ref":"#/$defs/alias"}},"required":["a","b"]}`, 0, 2,
		},
		{
			"a property whose definitions refer to each other",
			`{` + closed + `,"$defs":{"a":{"$ref":"#/$defs/b"},"b":{"$ref":"#/$defs/a"}},"properties":{"x":{"$ref":"#/$defs/a"}},"required":["x"]}`, 0, 0,
		},
		{
			"a definition nothing refers to is not part of the answer",
			`{` + closed + `,"$defs":{"unused":{` + closed + `,"properties":{"a":{"type":"string"}}}},"properties":{}}`, 0, 0,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			check := func(optional, union int) error {
				return structuredoutput.RequireWithinLimits(json.RawMessage(tc.schema),
					structuredoutput.Limits{Vendor: "the vendor", OptionalProperties: optional, UnionTypedProperties: union})
			}
			if err := check(tc.optional, tc.union); err != nil {
				t.Fatalf("a schema at the limit passes: %v", err)
			}
			for _, over := range []struct {
				count, optional, union int
				refusal                string
			}{
				{tc.optional, tc.optional - 1, tc.union, "%d optional properties, the vendor takes at most %d"},
				{tc.union, tc.optional, tc.union - 1, "%d union-typed properties, the vendor takes at most %d"},
			} {
				err := check(over.optional, over.union)
				if !errors.Is(err, llms.ErrStructuredOutputConfig) {
					t.Fatalf("one above the limit is a configuration error, got %v", err)
				}
				if want := fmt.Sprintf(over.refusal, over.count, over.count-1); !strings.Contains(err.Error(), want) {
					t.Errorf("error %q does not say %q", err, want)
				}
			}
		})
	}
}

func mustCompile(t *testing.T, schema string) *structuredoutput.Compiled {
	t.Helper()
	c, err := structuredoutput.Compile(json.RawMessage(schema))
	if err != nil {
		t.Fatalf("compile: %v", err)
	}
	return c
}
