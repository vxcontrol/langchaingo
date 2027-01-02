package googleai

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/streaming"
	"google.golang.org/genai"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNew(t *testing.T) {
	t.Parallel()
	ctx := t.Context()

	tests := []struct {
		name        string
		opts        []Option
		wantErr     bool
		errContains string
	}{
		{
			name: "success with API key",
			opts: []Option{
				WithAPIKey("test-api-key"),
			},
			wantErr: false,
		},
		{
			name: "success with default options",
			opts: []Option{
				WithAPIKey("test-api-key"),
			},
			wantErr: false,
		},
		{
			name: "success with custom options",
			opts: []Option{
				WithAPIKey("test-api-key"),
				WithDefaultModel("custom-model"),
				WithDefaultTemperature(0.8),
				WithDefaultTopK(5),
				WithDefaultTopP(0.9),
				WithDefaultMaxTokens(1000),
				WithDefaultCandidateCount(2),
				WithHarmThreshold(HarmBlockMediumAndAbove),
			},
			wantErr: false,
		},
		{
			name: "success with cloud options",
			opts: []Option{
				WithCloudProject("test-project"),
				WithCloudLocation("us-central1"),
			},
			wantErr:     true,
			errContains: "failed to find default credentials",
		},
		{
			name: "success with embedding model",
			opts: []Option{
				WithAPIKey("test-api-key"),
				WithDefaultEmbeddingModel("embedding-002"),
			},
			wantErr: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			client, err := New(ctx, tt.opts...)
			if tt.wantErr {
				assert.Error(t, err)
				if tt.errContains != "" {
					assert.Contains(t, err.Error(), tt.errContains)
				}
			} else {
				assert.NoError(t, err)
				assert.NotNil(t, client)
				assert.NotNil(t, client.opts)
			}
		})
	}
}

func TestDefaultOptions(t *testing.T) {
	t.Parallel()

	opts := DefaultOptions()

	assert.Equal(t, "gemini-2.5-flash", opts.DefaultModel)
	assert.Equal(t, "gemini-embedding-001", opts.DefaultEmbeddingModel)
	assert.Equal(t, 1, opts.DefaultCandidateCount)
	assert.Equal(t, llms.DefaultMaxTokens, opts.DefaultMaxTokens)
	assert.Zero(t, opts.DefaultTemperature)
	assert.Zero(t, opts.DefaultTopK)
	assert.Zero(t, opts.DefaultTopP)
	assert.Equal(t, HarmBlockNone, opts.HarmThreshold)
	assert.Empty(t, opts.CloudProject)
	assert.Empty(t, opts.CloudLocation)
}

func TestOptions(t *testing.T) { //nolint:funlen // comprehensive test //nolint:funlen // comprehensive test
	t.Parallel()

	t.Run("WithAPIKey", func(t *testing.T) {
		opts := &Options{}
		WithAPIKey("test-key")(opts)
		assert.Len(t, opts.ClientOptions, 1)
	})

	t.Run("WithCredentialsJSON", func(t *testing.T) {
		opts := &Options{}
		creds := []byte(`{"type":"service_account"}`)
		WithCredentialsJSON(creds)(opts)
		assert.Len(t, opts.ClientOptions, 1)
	})

	t.Run("WithCredentialsJSON empty", func(t *testing.T) {
		opts := &Options{}
		WithCredentialsJSON(nil)(opts)
		assert.Len(t, opts.ClientOptions, 0)
	})

	t.Run("WithCredentialsFile", func(t *testing.T) {
		opts := &Options{}
		WithCredentialsFile("path/to/file.json")(opts)
		assert.Len(t, opts.ClientOptions, 1)
	})

	t.Run("WithCredentialsFile empty", func(t *testing.T) {
		opts := &Options{}
		WithCredentialsFile("")(opts)
		assert.Len(t, opts.ClientOptions, 0)
	})

	t.Run("WithRest", func(t *testing.T) {
		opts := &Options{}
		WithRest()(opts)
		assert.Empty(t, opts.ClientOptions,
			"the SDK speaks REST on every backend, so the option has nothing to add")
	})

	t.Run("WithHTTPClient", func(t *testing.T) {
		opts := &Options{}
		WithHTTPClient(nil)(opts)
		assert.Len(t, opts.ClientOptions, 1)
	})

	t.Run("WithCloudProject", func(t *testing.T) {
		opts := &Options{}
		WithCloudProject("test-project")(opts)
		assert.Equal(t, "test-project", opts.CloudProject)
	})

	t.Run("WithCloudLocation", func(t *testing.T) {
		opts := &Options{}
		WithCloudLocation("us-central1")(opts)
		assert.Equal(t, "us-central1", opts.CloudLocation)
	})

	t.Run("WithDefaultModel", func(t *testing.T) {
		opts := &Options{}
		WithDefaultModel("custom-model")(opts)
		assert.Equal(t, "custom-model", opts.DefaultModel)
	})

	t.Run("WithDefaultEmbeddingModel", func(t *testing.T) {
		opts := &Options{}
		WithDefaultEmbeddingModel("embedding-002")(opts)
		assert.Equal(t, "embedding-002", opts.DefaultEmbeddingModel)
	})

	t.Run("WithDefaultCandidateCount", func(t *testing.T) {
		opts := &Options{}
		WithDefaultCandidateCount(3)(opts)
		assert.Equal(t, 3, opts.DefaultCandidateCount)
	})

	t.Run("WithDefaultMaxTokens", func(t *testing.T) {
		opts := &Options{}
		WithDefaultMaxTokens(1000)(opts)
		assert.Equal(t, 1000, opts.DefaultMaxTokens)
	})

	t.Run("WithDefaultTemperature", func(t *testing.T) {
		opts := &Options{}
		WithDefaultTemperature(0.8)(opts)
		assert.Equal(t, 0.8, opts.DefaultTemperature)
	})

	t.Run("WithDefaultTopK", func(t *testing.T) {
		opts := &Options{}
		WithDefaultTopK(5)(opts)
		assert.Equal(t, 5, opts.DefaultTopK)
	})

	t.Run("WithDefaultTopP", func(t *testing.T) {
		opts := &Options{}
		WithDefaultTopP(0.9)(opts)
		assert.Equal(t, 0.9, opts.DefaultTopP)
	})

	t.Run("WithHarmThreshold", func(t *testing.T) {
		opts := &Options{}
		WithHarmThreshold(HarmBlockMediumAndAbove)(opts)
		assert.Equal(t, HarmBlockMediumAndAbove, opts.HarmThreshold)
	})
}

func TestEnsureAuthPresent(t *testing.T) {
	// Cannot use t.Parallel() with t.Setenv()

	t.Run("no auth options, no env var", func(t *testing.T) {
		t.Setenv("GOOGLE_API_KEY", "")
		opts := &Options{}
		opts.EnsureAuthPresent()
		assert.Len(t, opts.ClientOptions, 0)
	})

	t.Run("no auth options, with env var", func(t *testing.T) {
		t.Setenv("GOOGLE_API_KEY", "test-key-from-env")
		opts := &Options{}
		opts.EnsureAuthPresent()
		assert.Len(t, opts.ClientOptions, 1)
	})

	t.Run("has auth options", func(t *testing.T) {
		t.Setenv("GOOGLE_API_KEY", "test-key-from-env")
		opts := &Options{}
		WithAPIKey("existing-key")(opts)
		initialLen := len(opts.ClientOptions)
		opts.EnsureAuthPresent()
		// Should not add another auth option
		assert.Len(t, opts.ClientOptions, initialLen)
	})
}

func TestHasAuthOptions(t *testing.T) {
	t.Parallel()

	t.Run("no options", func(t *testing.T) {
		assert.False(t, hasAuthOptions(nil))
	})

	// Note: Testing hasAuthOptions with actual options is complex due to the use of reflection
	// and the private nature of the option types. The function is already tested indirectly
	// through EnsureAuthPresent tests.
}

func TestHarmBlockThresholdConstants(t *testing.T) {
	t.Parallel()

	assert.Equal(t, "HARM_BLOCK_THRESHOLD_UNSPECIFIED", string(HarmBlockUnspecified))
	assert.Equal(t, "BLOCK_LOW_AND_ABOVE", string(HarmBlockLowAndAbove))
	assert.Equal(t, "BLOCK_MEDIUM_AND_ABOVE", string(HarmBlockMediumAndAbove))
	assert.Equal(t, "BLOCK_ONLY_HIGH", string(HarmBlockOnlyHigh))
	assert.Equal(t, "BLOCK_NONE", string(HarmBlockNone))
}

func TestConstants(t *testing.T) {
	t.Parallel()

	assert.Equal(t, "citations", CITATIONS)
	assert.Equal(t, "safety", SAFETY)
	assert.Equal(t, "system", RoleSystem)
	assert.Equal(t, "model", RoleModel)
	assert.Equal(t, "user", RoleUser)
	assert.Equal(t, "tool", RoleTool)
	assert.Equal(t, "application/json", ResponseMIMETypeJson)
}

func TestErrorConstants(t *testing.T) {
	t.Parallel()

	assert.Equal(t, "no content in generation response", ErrNoContentInResponse.Error())
	assert.Equal(t, "unknown part type in generation response", ErrUnknownPartInResponse.Error())
	assert.Equal(t, "invalid mime type on content", ErrInvalidMimeType.Error())
}

func TestGoogleAIImplementsModelInterface(t *testing.T) {
	t.Parallel()

	// This test ensures GoogleAI implements the llms.Model interface
	var _ llms.Model = &GoogleAI{}
}

func TestConvertToolsRefusesWhatIsNotAFunctionWithASchema(t *testing.T) {
	t.Parallel()

	for _, none := range [][]llms.Tool{nil, {}} {
		result, err := convertTools(none)
		require.NoError(t, err)
		assert.Nil(t, result)
	}

	_, err := convertTools([]llms.Tool{{Type: "unsupported"}})
	require.ErrorContains(t, err, "unsupported type")

	_, err = convertTools([]llms.Tool{{Type: "function", Function: &llms.FunctionDefinition{Name: "test", Parameters: "invalid"}}})
	require.ErrorContains(t, err, "unsupported type")
}

func TestAToolSchemaReachesGoogleAsTheCallerWroteIt(t *testing.T) {
	t.Parallel()

	for name, schema := range map[string]string{
		"an MCP server's": `{
			"$schema": "http://json-schema.org/draft-07/schema#", "type": "object", "additionalProperties": false,
			"required": ["path"],
			"properties": {
				"path": {"type": "string", "minLength": 1, "pattern": "^/", "examples": ["/etc/hosts"]},
				"note": {"type": ["string", "null"], "description": "optional"},
				"limit": {"anyOf": [{"type": "integer", "minimum": 1, "maximum": 9007199254740993}, {"type": "null"}], "default": null},
				"headers": {"type": "object", "additionalProperties": {"type": "string"}},
				"tags": {"type": "array"}
			}}`,
		"nested objects and arrays": `{"type": "object", "required": ["items"], "properties": {"items": {"type": "array", "items": {
			"type": "object", "required": ["id"], "properties": {"id": {"type": "string", "enum": ["a", "b"]}}}}}}`,
		"no arguments": `{"type": "object", "properties": {}}`,
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			result, err := convertTools([]llms.Tool{{Type: "function", Function: &llms.FunctionDefinition{
				Name: "read", Description: "reads", Parameters: json.RawMessage(schema),
			}}})
			require.NoError(t, err)
			sent, err := json.Marshal(result)
			require.NoError(t, err)
			assert.JSONEq(t, `[{"functionDeclarations": [{"name": "read", "description": "reads", "parametersJsonSchema": `+schema+`}]}]`,
				string(sent))
			if name == "an MCP server's" {
				assert.Contains(t, string(sent), "9007199254740993")
			}
		})
	}
}

func TestANullPartOfAnAnswerIsSkipped(t *testing.T) {
	t.Parallel()

	resp, err := convertResponse(&genai.GenerateContentResponse{Candidates: []*genai.Candidate{{
		Content: &genai.Content{Parts: []*genai.Part{nil, {Text: "kept"}, {FunctionCall: &genai.FunctionCall{Name: "clock"}}}},
	}}})
	require.NoError(t, err)
	assert.Equal(t, "kept", resp.Choices[0].Content)
	assert.Equal(t, "{}", resp.Choices[0].ToolCalls[0].FunctionCall.Arguments, "Google sends no args for a call without any")
}

func TestConvertPartsSendsAnImageLinkWithItsImageMIMEType(t *testing.T) {
	t.Parallel()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "image/png")
		_, _ = w.Write([]byte("png-bytes"))
	}))
	t.Cleanup(srv.Close)

	parts, err := convertParts(t.Context(), []llms.ContentPart{llms.ImageURLPart(srv.URL + "/parrot.png")})
	require.NoError(t, err)
	require.Len(t, parts, 1)
	require.NotNil(t, parts[0].InlineData)
	assert.Equal(t, "image/png", parts[0].InlineData.MIMEType, "Gemini refuses a bare subtype such as png")
	assert.Equal(t, []byte("png-bytes"), parts[0].InlineData.Data)
}

func TestConvertPartsTypesAnImageLinkWithoutAContentTypeByItsBytes(t *testing.T) {
	t.Parallel()

	png := []byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n', 0, 0, 0, 0x0D}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header()["Content-Type"] = nil
		_, _ = w.Write(png)
	}))
	t.Cleanup(srv.Close)

	parts, err := convertParts(t.Context(), []llms.ContentPart{llms.ImageURLPart(srv.URL + "/parrot")})
	require.NoError(t, err)
	require.Len(t, parts, 1)
	require.NotNil(t, parts[0].InlineData)
	assert.Equal(t, "image/png", parts[0].InlineData.MIMEType)
	assert.Equal(t, png, parts[0].InlineData.Data)
}

func TestConvertPartsRefusesALinkThatServesNoImage(t *testing.T) {
	t.Parallel()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/login":
			w.Header().Set("Content-Type", "text/html; charset=utf-8")
			_, _ = w.Write([]byte("<!DOCTYPE html><html>sign in</html>"))
		case "/empty.png":
			w.Header().Set("Content-Type", "image/png")
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)

	_, err := convertParts(t.Context(), []llms.ContentPart{llms.ImageURLPart(srv.URL + "/login")})
	require.ErrorContains(t, err, "url does not point to an image")

	_, err = convertParts(t.Context(), []llms.ContentPart{llms.ImageURLPart(srv.URL + "/gone.png")})
	require.ErrorContains(t, err, "404 Not Found")

	_, err = convertParts(t.Context(), []llms.ContentPart{llms.ImageURLPart(srv.URL + "/empty.png")})
	require.ErrorContains(t, err, "empty body")
}

func TestACancelledCallStopsTheDownloadOfItsImage(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancel(t.Context())
	srv := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
		cancel()
		<-r.Context().Done()
	}))
	t.Cleanup(srv.Close)

	llm, err := New(ctx, WithAPIKey("key"), WithDefaultModel("gemini-3.8-flash"))
	require.NoError(t, err)
	_, err = llm.GenerateContent(ctx, []llms.MessageContent{{
		Role: llms.ChatMessageTypeHuman, Parts: []llms.ContentPart{llms.TextPart("what is it"), llms.ImageURLPart(srv.URL)},
	}})
	require.ErrorIs(t, err, context.Canceled)
}

func TestFunctionCallIDWrappers(t *testing.T) {
	t.Run("ensureFunctionCallID", func(t *testing.T) {
		testCases := []struct {
			name     string
			input    string
			expected func(string) bool
		}{
			{
				name:  "empty ID generates new ID",
				input: "",
				expected: func(result string) bool {
					return strings.HasPrefix(result, GENERATED_FUNCTION_CALL_ID_PREFIX) && len(result) == len(GENERATED_FUNCTION_CALL_ID_PREFIX)+16
				},
			},
			{
				name:  "existing ID is preserved",
				input: "existing-id-123",
				expected: func(result string) bool {
					return result == "existing-id-123"
				},
			},
			{
				name:  "generated ID is unique",
				input: "",
				expected: func(result string) bool {
					result2 := ensureFunctionCallID("")
					return result != result2 && strings.HasPrefix(result, GENERATED_FUNCTION_CALL_ID_PREFIX)
				},
			},
		}

		for _, tc := range testCases {
			t.Run(tc.name, func(t *testing.T) {
				result := ensureFunctionCallID(tc.input)
				assert.True(t, tc.expected(result), "Result: %s", result)
			})
		}
	})

	t.Run("cleanFunctionCallID", func(t *testing.T) {
		testCases := []struct {
			name     string
			input    string
			expected string
		}{
			{
				name:     "generated ID is cleaned",
				input:    GENERATED_FUNCTION_CALL_ID_PREFIX + "1234567890abcdef",
				expected: "",
			},
			{
				name:     "backend ID is preserved",
				input:    "backend-provided-id",
				expected: "backend-provided-id",
			},
			{
				name:     "empty ID remains empty",
				input:    "",
				expected: "",
			},
			{
				name:     "similar prefix but not exact match is preserved",
				input:    "fcal_not_exact_prefix",
				expected: "fcal_not_exact_prefix",
			},
		}

		for _, tc := range testCases {
			t.Run(tc.name, func(t *testing.T) {
				result := cleanFunctionCallID(tc.input)
				assert.Equal(t, tc.expected, result)
			})
		}
	})

	t.Run("roundtrip ID handling", func(t *testing.T) {
		// Test that generated IDs are properly cleaned
		generatedID := ensureFunctionCallID("")
		cleanedID := cleanFunctionCallID(generatedID)
		assert.Equal(t, "", cleanedID, "Generated ID should be cleaned to empty string")

		// Test that backend IDs survive roundtrip
		backendID := "backend-id-123"
		ensuredID := ensureFunctionCallID(backendID)
		cleanedID = cleanFunctionCallID(ensuredID)
		assert.Equal(t, backendID, cleanedID, "Backend ID should survive roundtrip")
	})
}

const googleSOSchema = `{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"],"additionalProperties":false}`

func googleSOOpts(mime *string) *llms.CallOptions {
	o := &llms.CallOptions{
		JSONMode:         true,
		ResponseMIMEType: mime,
		StructuredOutput: &llms.StructuredOutputConfig{Name: "s", Schema: json.RawMessage(googleSOSchema)},
	}
	return o
}

func strPtr(s string) *string { return &s }

func TestApplyGoogleResponseFormat_StructuredOutput(t *testing.T) {
	t.Parallel()

	t.Run("absent MIME defaults to application/json and sets schema", func(t *testing.T) {
		t.Parallel()
		cfg := &genai.GenerateContentConfig{}
		if err := applyGoogleResponseFormat(cfg, googleSOOpts(nil)); err != nil {
			t.Fatal(err)
		}
		if cfg.ResponseMIMEType != ResponseMIMETypeJson {
			t.Errorf("MIME = %q, want application/json", cfg.ResponseMIMEType)
		}
		if cfg.ResponseJsonSchema == nil {
			t.Error("ResponseJsonSchema must be set")
		}
		if cfg.ResponseSchema != nil {
			t.Error("ResponseSchema and ResponseJsonSchema must not both be set")
		}
	})

	t.Run("explicit application/json is compatible", func(t *testing.T) {
		t.Parallel()
		cfg := &genai.GenerateContentConfig{}
		if err := applyGoogleResponseFormat(cfg, googleSOOpts(strPtr(ResponseMIMETypeJson))); err != nil {
			t.Fatal(err)
		}
		if cfg.ResponseJsonSchema == nil {
			t.Error("ResponseJsonSchema must be set")
		}
	})

	t.Run("other MIME conflicts", func(t *testing.T) {
		t.Parallel()
		cfg := &genai.GenerateContentConfig{}
		err := applyGoogleResponseFormat(cfg, googleSOOpts(strPtr("text/plain")))
		var conflict *llms.ErrStructuredOutputConflict
		if !errors.As(err, &conflict) {
			t.Fatalf("want ErrStructuredOutputConflict, got %v", err)
		}
	})

	t.Run("schema-less JSONMode unchanged", func(t *testing.T) {
		t.Parallel()
		cfg := &genai.GenerateContentConfig{}
		if err := applyGoogleResponseFormat(cfg, &llms.CallOptions{JSONMode: true}); err != nil {
			t.Fatal(err)
		}
		if cfg.ResponseMIMEType != ResponseMIMETypeJson {
			t.Errorf("MIME = %q, want application/json", cfg.ResponseMIMEType)
		}
		if cfg.ResponseJsonSchema != nil {
			t.Error("schema-less mode must not set ResponseJsonSchema")
		}
	})
}

func TestValidateGoogleStructuredOutput(t *testing.T) {
	t.Parallel()
	opts := googleSOOpts(nil)

	mk := func(choices ...*llms.ContentChoice) *llms.ContentResponse {
		return &llms.ContentResponse{Choices: choices}
	}
	stop := string(genai.FinishReasonStop)
	maxTok := string(genai.FinishReasonMaxTokens)

	t.Run("valid STOP passes", func(t *testing.T) {
		t.Parallel()
		err := validateGoogleStructuredOutput(opts, mk(&llms.ContentChoice{Content: `{"answer":"ok"}`, StopReason: stop}))
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
	})

	t.Run("invalid STOP fails typed", func(t *testing.T) {
		t.Parallel()
		err := validateGoogleStructuredOutput(opts, mk(&llms.ContentChoice{Content: `{"answer":5}`, StopReason: stop}))
		var ve *llms.ErrStructuredOutputValidation
		if !errors.As(err, &ve) {
			t.Fatalf("want ErrStructuredOutputValidation, got %v", err)
		}
	})

	t.Run("a tool turn is not a final answer", func(t *testing.T) {
		t.Parallel()
		err := validateGoogleStructuredOutput(opts, mk(&llms.ContentChoice{
			Content:    "",
			StopReason: stop,
			ToolCalls: []llms.ToolCall{{
				ID:           "call_1",
				Type:         "function",
				FunctionCall: &llms.FunctionCall{Name: "getWeather", Arguments: `{"city":"Paris"}`},
			}},
		}))
		if err != nil {
			t.Fatalf("a STOP turn carrying tool calls must not be validated as JSON: %v", err)
		}
	})

	t.Run("MAX_TOKENS is skipped", func(t *testing.T) {
		t.Parallel()
		err := validateGoogleStructuredOutput(opts, mk(&llms.ContentChoice{Content: `{"answer"`, StopReason: maxTok}))
		if err != nil {
			t.Fatalf("MAX_TOKENS must be skipped, got %v", err)
		}
	})

	t.Run("multiple candidates report failing index", func(t *testing.T) {
		t.Parallel()
		err := validateGoogleStructuredOutput(opts, mk(
			&llms.ContentChoice{Content: `{"answer":"ok"}`, StopReason: stop},
			&llms.ContentChoice{Content: `{"answer":true}`, StopReason: stop},
		))
		var ve *llms.ErrStructuredOutputValidation
		if !errors.As(err, &ve) || ve.Choice != 1 {
			t.Fatalf("want validation error at choice 1, got %v", err)
		}
	})
}

type stubStreamTransport struct{ body string }

func (t stubStreamTransport) RoundTrip(*http.Request) (*http.Response, error) {
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       io.NopCloser(strings.NewReader(t.body)),
	}, nil
}

func TestGenerateContentKeepsPartialResponseWhenStreamingFuncFails(t *testing.T) {
	t.Parallel()

	chunk := `{"candidates":[{"content":{"parts":[{"text":"partial answer"}],` +
		`"role":"model"},"finishReason":"STOP","index":0}]}`
	llm, err := New(t.Context(),
		WithAPIKey("test-api-key"),
		WithRest(),
		WithHTTPClient(&http.Client{Transport: stubStreamTransport{body: "data: " + chunk + "\n\n"}}),
	)
	require.NoError(t, err)

	errAbort := errors.New("caller stopped the stream")
	resp, err := llm.GenerateContent(t.Context(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
		llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return errAbort }),
	)

	require.ErrorIs(t, err, errAbort)
	require.NotNil(t, resp)
	require.Equal(t, "partial answer", resp.Choices[0].Content)
}

type captureTransport struct {
	body []byte
	resp string
}

func (t *captureTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	if r.Body != nil {
		t.body, _ = io.ReadAll(r.Body)
	}
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"application/json"}},
		Body:       io.NopCloser(strings.NewReader(t.resp)),
	}, nil
}

func TestOnlyConfiguredSamplingReachesTheWire(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		name  string
		opts  []Option
		call  []llms.CallOption
		want  map[string]float64
		model string
	}{
		{name: "gemini-3 with nothing configured", model: "gemini-3-flash", want: map[string]float64{}},
		{name: "gemini-2.5 with nothing configured", model: "gemini-2.5-flash", want: map[string]float64{}},
		{
			name:  "gemini-3 with a configured default",
			model: "gemini-3-flash",
			opts:  []Option{WithDefaultTemperature(0.2)},
			want:  map[string]float64{"temperature": 0.2},
		},
		{
			name:  "a configured zero temperature",
			model: "gemini-2.5-flash",
			opts:  []Option{WithDefaultTemperature(0)},
			want:  map[string]float64{"temperature": 0},
		},
		{
			name:  "a configured zero top_k",
			model: "gemini-2.5-flash",
			opts:  []Option{WithDefaultTopK(0)},
			want:  map[string]float64{"topK": 0},
		},
		{
			name:  "a configured zero top_p",
			model: "gemini-2.5-flash",
			opts:  []Option{WithDefaultTopP(0)},
			want:  map[string]float64{"topP": 0},
		},
		{
			name:  "configured top_k and top_p",
			model: "gemini-2.5-flash",
			opts:  []Option{WithDefaultTopK(40), WithDefaultTopP(0.8)},
			want:  map[string]float64{"topK": 40, "topP": 0.8},
		},
		{
			name:  "the call's own values win over the configured ones",
			model: "gemini-2.5-flash",
			opts:  []Option{WithDefaultTemperature(0.2), WithDefaultTopK(40)},
			call:  []llms.CallOption{llms.WithTemperature(0.7), llms.WithTopK(5), llms.WithTopP(0.5)},
			want:  map[string]float64{"temperature": 0.7, "topK": 5, "topP": 0.5},
		},
		{
			name:  "a thinking gemini-3 call keeps the caller's sampling",
			model: "gemini-3-flash",
			call:  []llms.CallOption{llms.WithTemperature(0.4), llms.WithTopP(0.8), llms.WithReasoning(llms.ReasoningHigh, 0)},
			want:  map[string]float64{"temperature": 0.4, "topP": 0.8},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			rt := &captureTransport{
				resp: `{"candidates":[{"content":{"parts":[{"text":"ok"}],"role":"model"},` +
					`"finishReason":"STOP","index":0}]}`,
			}
			opts := append([]Option{
				WithAPIKey("test-api-key"),
				WithRest(),
				WithDefaultModel(tc.model),
				WithHTTPClient(&http.Client{Transport: rt}),
			}, tc.opts...)

			llm, err := New(t.Context(), opts...)
			require.NoError(t, err)

			_, err = llm.GenerateContent(t.Context(),
				[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, tc.call...)
			require.NoError(t, err)

			var payload struct {
				GenerationConfig map[string]any `json:"generationConfig"`
			}
			require.NoError(t, json.Unmarshal(rt.body, &payload))
			got := map[string]float64{}
			for _, field := range []string{"temperature", "topK", "topP"} {
				if value, ok := payload.GenerationConfig[field].(float64); ok {
					got[field] = value
				}
			}
			assert.InDeltaMapValues(t, tc.want, got, 1e-6)
			assert.Len(t, got, len(tc.want))
		})
	}
}

func TestMaxTokensAboveInt32DoesNotGoNegative(t *testing.T) {
	t.Parallel()
	cases := []struct {
		in   int
		want int32
	}{
		{16384, 16384},
		{math.MaxInt32, math.MaxInt32},
		{math.MaxInt32 + 1, math.MaxInt32},
		{3_000_000_000, math.MaxInt32},
		{math.MinInt32 - 1, math.MinInt32},
	}
	for _, tc := range cases {
		n := tc.in
		if got := convertToInt32(&n); got != tc.want {
			t.Errorf("convertToInt32(%d) = %d, want %d", tc.in, got, tc.want)
		}
		if got := convertToInt32Pointer(&n); got == nil || *got != tc.want {
			t.Errorf("convertToInt32Pointer(%d) = %v, want %d", tc.in, got, tc.want)
		}
	}
}

func TestWithEndpointAddressesTheVertexBackendToo(t *testing.T) {
	t.Parallel()

	var gotPath string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"role":"model","parts":[{"text":"hi"}]},` +
			`"finishReason":"STOP"}],"usageMetadata":{}}`))
	}))
	defer server.Close()

	llm, err := New(t.Context(), WithCloudProject("hotel-desk"), WithCloudLocation("europe-west4"),
		WithEndpoint(server.URL), WithHTTPClient(server.Client()), WithDefaultModel("gemini-2.5-flash"))
	require.NoError(t, err)

	_, err = llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hello")})
	require.NoError(t, err)
	assert.Contains(t, gotPath, "/projects/hotel-desk/locations/europe-west4/")
}

func TestTheCallersEndpointReachesTheRequest(t *testing.T) {
	t.Parallel()

	var gotPath string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"role":"model","parts":[{"text":"hi"}]},` +
			`"finishReason":"STOP"}],"usageMetadata":{}}`))
	}))
	defer server.Close()

	llm, err := New(t.Context(), WithAPIKey("test-key"), WithEndpoint(server.URL), WithDefaultModel("gemini-2.5-flash"))
	require.NoError(t, err)

	_, err = llm.GenerateContent(t.Context(), []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "hello"),
	})
	require.NoError(t, err)
	assert.Contains(t, gotPath, "gemini-2.5-flash",
		"the request must reach the caller's endpoint, not generativelanguage.googleapis.com")
}

func TestNewRefusesTheOptionsThisDoorCannotCarry(t *testing.T) {
	t.Parallel()

	for name, opt := range map[string]Option{
		"WithGRPCConn": WithGRPCConn(nil),
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			_, err := New(t.Context(), WithAPIKey("test-key"), opt)

			var notHonored *ErrOptionNotHonored
			require.ErrorAs(t, err, &notHonored,
				"an option the door drops must be refused, not ignored")
			assert.Contains(t, notHonored.Options, name)
		})
	}
}

func TestCallReturnsTheAnswerToTheSinglePrompt(t *testing.T) {
	t.Parallel()

	rt := &captureTransport{resp: `{"candidates":[{"content":{"role":"model","parts":[{"text":"4"}]},` +
		`"finishReason":"STOP"}],"usageMetadata":{}}`}
	llm, err := New(t.Context(), WithAPIKey("unit-test-key"), WithDefaultModel("gemini-2.5-flash"),
		WithHTTPClient(&http.Client{Transport: rt}))
	require.NoError(t, err)

	answer, err := llm.Call(t.Context(), "What is 2 + 2?")
	require.NoError(t, err)
	assert.Equal(t, "4", answer)
	assert.Contains(t, string(rt.body), "What is 2 + 2?")
}

func TestAStreamedCallIsHeardByTheCallback(t *testing.T) {
	t.Parallel()

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`data: {"candidates":[{"content":{"role":"model","parts":[` +
			`{"functionCall":{"id":"c1","name":"lookup","args":{"city":"Paris"}}}]},"finishReason":"STOP"}]}` + "\n\n"))
	}))
	t.Cleanup(server.Close)
	llm, err := New(t.Context(), WithAPIKey("test-key"), WithEndpoint(server.URL), WithDefaultModel("gemini-2.5-flash"))
	require.NoError(t, err)

	var heard []streaming.ToolCall
	resp, err := llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hello")},
		llms.WithStreamingFunc(func(_ context.Context, chunk streaming.Chunk) error {
			if chunk.Type == streaming.ChunkTypeToolCall {
				heard = append(heard, chunk.ToolCall)
			}
			return nil
		}))

	require.NoError(t, err)
	require.Len(t, resp.Choices[0].ToolCalls, 1)
	assert.Equal(t, []streaming.ToolCall{streaming.NewToolCall("c1", "lookup", `{"city":"Paris"}`)}, heard)
}

func TestJSONModeAndTheJSONTypeAskForTheSame(t *testing.T) {
	t.Parallel()

	for name, tc := range map[string]struct {
		opts []llms.CallOption
		want string
		fits bool
	}{
		"nothing asked":           {nil, "", true},
		"JSON mode":               {[]llms.CallOption{llms.WithJSONMode()}, ResponseMIMETypeJson, true},
		"the JSON type":           {[]llms.CallOption{llms.WithResponseMIMEType(ResponseMIMETypeJson)}, ResponseMIMETypeJson, true},
		"another type":            {[]llms.CallOption{llms.WithResponseMIMEType("text/x.enum")}, "text/x.enum", true},
		"both":                    {[]llms.CallOption{llms.WithJSONMode(), llms.WithResponseMIMEType(ResponseMIMETypeJson)}, ResponseMIMETypeJson, true},
		"JSON mode, another type": {[]llms.CallOption{llms.WithJSONMode(), llms.WithResponseMIMEType("text/x.enum")}, "", false},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			var opts llms.CallOptions
			for _, opt := range tc.opts {
				opt(&opts)
			}
			var config genai.GenerateContentConfig
			err := applyGoogleResponseFormat(&config, &opts)

			require.Equal(t, tc.fits, err == nil, "%v", err)
			if tc.fits {
				assert.Equal(t, tc.want, config.ResponseMIMEType)
			}
		})
	}
}
