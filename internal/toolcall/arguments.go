// Package toolcall decodes the arguments a model sent with a tool call.
package toolcall

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"reflect"
	"strings"
)

// ErrNotAnObject reports arguments that are not a JSON object.
var ErrNotAnObject = errors.New("toolcall: arguments are not a JSON object")

// Field is one argument, carrying the key order the model sent.
type Field struct {
	Key   string
	Value any
}

// DecodeFields decodes tool call arguments, keeping the order of the keys and
// the exact value of integers wider than float64 can hold.
func DecodeFields(raw string) ([]Field, error) {
	if absent(raw) {
		return nil, nil
	}
	dec := json.NewDecoder(strings.NewReader(raw))
	dec.UseNumber()

	open, err := dec.Token()
	if err != nil {
		return nil, malformed(err)
	}
	if delim, ok := open.(json.Delim); !ok || delim != '{' {
		return nil, fmt.Errorf("%w: %s", ErrNotAnObject, raw)
	}

	var fields []Field
	for dec.More() {
		key, err := dec.Token()
		if err != nil {
			return nil, malformed(err)
		}
		name, ok := key.(string)
		if !ok {
			return nil, fmt.Errorf("%w: %s", ErrNotAnObject, raw)
		}
		var value any
		if err := dec.Decode(&value); err != nil {
			return nil, malformed(err)
		}
		fields = append(fields, Field{Key: name, Value: exactNumbers(value)})
	}
	if _, err := dec.Token(); err != nil {
		return nil, malformed(err)
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return nil, fmt.Errorf("%w: data follows the object: %s", ErrNotAnObject, raw)
	}

	return fields, nil
}

// malformed keeps the parser's words and not its error: io.ErrUnexpectedEOF is what a caller
// takes for a lost connection and sends again.
func malformed(err error) error {
	return fmt.Errorf("%w: %s", ErrNotAnObject, err.Error())
}

func Normalize(raw string) string {
	if absent(raw) {
		return "{}"
	}
	return raw
}

func Schema(parameters any) any {
	if NoParameters(parameters) {
		return map[string]any{"type": "object", "properties": map[string]any{}}
	}
	return parameters
}

func SchemaValue(parameters any) (any, error) {
	encoded, err := json.Marshal(Schema(parameters))
	if err != nil {
		return nil, err
	}
	dec := json.NewDecoder(bytes.NewReader(encoded))
	dec.UseNumber()
	var value any
	if err := dec.Decode(&value); err != nil {
		return nil, err
	}
	return exactNumbers(value), nil
}

func NoParameters(parameters any) bool {
	if raw, ok := parameters.(json.RawMessage); ok {
		return absent(string(raw))
	}
	if parameters == nil {
		return true
	}
	switch value := reflect.ValueOf(parameters); value.Kind() {
	case reflect.Map:
		return value.Len() == 0
	case reflect.Pointer, reflect.Slice, reflect.Interface:
		return value.IsNil()
	default:
		return false
	}
}

func absent(raw string) bool {
	trimmed := strings.TrimSpace(raw)
	return trimmed == "" || trimmed == "null" || trimmed == "{}"
}

// Decode decodes tool call arguments into a map, keeping integers exact.
func Decode(raw string) (map[string]any, error) {
	fields, err := DecodeFields(raw)
	if err != nil {
		return nil, err
	}

	arguments := make(map[string]any, len(fields))
	for _, field := range fields {
		arguments[field.Key] = field.Value
	}

	return arguments, nil
}

func exactNumbers(value any) any {
	switch typed := value.(type) {
	case map[string]any:
		for key, item := range typed {
			typed[key] = exactNumbers(item)
		}
	case []any:
		for i, item := range typed {
			typed[i] = exactNumbers(item)
		}
	case json.Number:
		if whole, err := typed.Int64(); err == nil {
			return whole
		}
		if fraction, err := typed.Float64(); err == nil {
			return fraction
		}
	}

	return value
}
