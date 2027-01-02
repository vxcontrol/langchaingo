package ollama

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/vxcontrol/langchaingo/internal/httprr"
	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/streaming"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func newTestClient(t *testing.T, opts ...Option) *LLM {
	t.Helper()

	// Set up httprr for recording/replaying HTTP interactions
	rr := httprr.OpenForTest(t, http.DefaultTransport)

	// Skip if no recording exists and we're not recording
	if !rr.Recording() {
		httprr.SkipIfNoCredentialsAndRecordingMissing(t)
	}

	// Scrub dynamic headers from requests to ensure consistent replay
	rr.ScrubReq(func(req *http.Request) error {
		// Remove Authorization header if present (from OLLAMA_API_KEY env)
		req.Header.Del("Authorization")
		return nil
	})

	// Default model for testing
	ollamaModel := "qwen3:8b"
	if envModel := os.Getenv("OLLAMA_TEST_MODEL"); envModel != "" {
		ollamaModel = envModel
	}

	// Default to localhost
	serverURL := "http://localhost:11434"
	if envURL := os.Getenv("OLLAMA_HOST"); envURL != "" && rr.Recording() {
		serverURL = envURL
	}

	// Always add server URL and HTTP client
	opts = append([]Option{
		WithServerURL(serverURL),
		WithHTTPClient(rr.Client()),
		WithModel(ollamaModel),
	}, opts...)

	c, err := New(opts...)
	require.NoError(t, err)
	return c
}

// newEmbeddingTestClient creates a test client configured for embedding operations
func newEmbeddingTestClient(t *testing.T, opts ...Option) *LLM {
	t.Helper()

	// Default embedding model
	embeddingModel := "nomic-embed-text"
	if envModel := os.Getenv("OLLAMA_EMBEDDING_MODEL"); envModel != "" {
		embeddingModel = envModel
	}

	// Use the embedding model by default
	opts = append([]Option{WithModel(embeddingModel)}, opts...)

	return newTestClient(t, opts...)
}

// newStreamingTestClient creates a test client optimized for streaming operations
// It bypasses httprr during replay to avoid chunked encoding issues
func newStreamingTestClient(t *testing.T, opts ...Option) *LLM {
	t.Helper()

	// Set up httprr for recording/replaying HTTP interactions
	rr := httprr.OpenForTest(t, http.DefaultTransport)

	// Skip if no recording exists and we're not recording
	if !rr.Recording() {
		httprr.SkipIfNoCredentialsAndRecordingMissing(t)
	}

	// Scrub dynamic headers from requests
	rr.ScrubReq(func(req *http.Request) error {
		req.Header.Del("Authorization")
		return nil
	})

	// Force using gemma3:1b for better performance
	ollamaModel := "gemma3:1b"

	// Default to localhost
	serverURL := "http://localhost:11434"
	if envURL := os.Getenv("OLLAMA_HOST"); envURL != "" && rr.Recording() {
		serverURL = envURL
	}

	// When recording, use direct HTTP client to avoid httprr interference with streaming
	opts = append([]Option{
		WithServerURL(serverURL),
		WithHTTPClient(rr.Client()),
		WithModel(ollamaModel),
	}, opts...)

	c, err := New(opts...)
	require.NoError(t, err)
	return c
}

func TestGenerateContent(t *testing.T) {
	ctx := t.Context()

	llm := newTestClient(t)

	parts := []llms.ContentPart{
		llms.TextContent{Text: "How many feet are in a nautical mile?"},
	}
	content := []llms.MessageContent{
		{
			Role:  llms.ChatMessageTypeHuman,
			Parts: parts,
		},
	}

	resp, err := llm.GenerateContent(ctx, content)
	require.NoError(t, err)

	assert.NotEmpty(t, resp.Choices)
	c1 := resp.Choices[0]
	assert.Regexp(t, "feet", strings.ToLower(c1.Content))
}

func TestToolCall(t *testing.T) {
	answers := []string{
		`{"model":"qwen3:8b","message":{"role":"assistant","content":"","thinking":"I should call getTime.",` +
			`"tool_calls":[{"id":"call_5mcuudtb","function":{"index":0,"name":"getTime","arguments":{}}}]},"done":true,"done_reason":"stop"}`,
		`{"model":"qwen3:8b","message":{"role":"assistant","content":"Today's date is August 13, 2010."},"done":true,"done_reason":"stop"}`,
	}
	llm, err := New(WithServerURL("http://ollama.test"), WithModel("qwen3:8b"), WithHTTPClient(&http.Client{
		Transport: showRoundTripper(func(*http.Request) (*http.Response, error) {
			answer := answers[0]
			answers = answers[1:]
			return showHTTPResponse(http.StatusOK, "application/json", answer), nil
		}),
	}))
	require.NoError(t, err)

	parts := []llms.ContentPart{
		llms.TextContent{Text: "Which date do we have today?"},
	}
	content := []llms.MessageContent{ //nolint:prealloc
		{
			Role:  llms.ChatMessageTypeHuman,
			Parts: parts,
		},
	}
	toolOption := llms.WithTools([]llms.Tool{{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        "getTime",
			Description: "Get the current time.",
			Parameters: map[string]any{
				"type":       "object",
				"properties": map[string]any{},
				"required":   []string{},
			},
			Strict: true,
		},
	}})

	resp, err := llm.GenerateContent(t.Context(), content, toolOption)
	require.NoError(t, err)

	require.NotEmpty(t, resp.Choices)
	c1 := resp.Choices[0]
	require.NotEmpty(t, c1.ToolCalls)
	t1 := c1.ToolCalls[0]
	require.Equal(t, "getTime", t1.FunctionCall.Name)

	content = append(content, llms.MessageContent{
		Role:  llms.ChatMessageTypeAI,
		Parts: []llms.ContentPart{t1},
	}, llms.MessageContent{
		Role: llms.ChatMessageTypeTool,
		Parts: []llms.ContentPart{
			llms.ToolCallResponse{
				ToolCallID: t1.ID,
				Name:       t1.FunctionCall.Name,
				Content:    "2010-08-13 20:15:00.033067589 +0100 CET m=+32.849928139",
			},
		},
	})

	resp, err = llm.GenerateContent(t.Context(), content, toolOption)
	require.NoError(t, err)
	require.NotEmpty(t, resp.Choices)
	c1 = resp.Choices[0]
	assert.Regexp(t, "2010", c1.Content)
	assert.Regexp(t, "13", c1.Content)
}

func TestWithFormat(t *testing.T) {
	ctx := t.Context()

	llm := newTestClient(t, WithFormat("json"))

	parts := []llms.ContentPart{
		llms.TextContent{Text: "How many feet are in a nautical mile? Respond with JSON containing the answer."},
	}
	content := []llms.MessageContent{
		{
			Role:  llms.ChatMessageTypeHuman,
			Parts: parts,
		},
	}

	resp, err := llm.GenerateContent(ctx, content)
	require.NoError(t, err)

	assert.NotEmpty(t, resp.Choices)
	c1 := resp.Choices[0]
	assert.Regexp(t, "feet", strings.ToLower(c1.Content))

	// check whether we got *any* kind of JSON object.
	var result map[string]any
	err = json.Unmarshal([]byte(c1.Content), &result)
	require.NoError(t, err)
	// The JSON should contain some information about feet or the answer
	assert.NotEmpty(t, result)
}

func TestStructuredOutput(t *testing.T) {
	ctx := t.Context()

	const cassette = "testdata/TestStructuredOutput.httprr"
	recording, err := httprr.Recording(cassette)
	require.NoError(t, err)
	if _, statErr := os.Stat(cassette); statErr != nil && !recording {
		t.Skip("no recording; run against a live Ollama server with -httprecord=. to record")
	}

	llm := newTestClient(t)

	schema := json.RawMessage(`{
		"type": "object",
		"properties": {
			"country": {"type": "string"},
			"capital": {"type": "string"}
		},
		"required": ["country", "capital"]
	}`)

	content := []llms.MessageContent{{
		Role:  llms.ChatMessageTypeHuman,
		Parts: []llms.ContentPart{llms.TextContent{Text: "What is the capital of France?"}},
	}}

	resp, err := llm.GenerateContent(ctx, content,
		llms.WithStructuredOutput(llms.StructuredOutputConfig{Name: "capital", Schema: schema}))
	require.NoError(t, err)
	require.NotEmpty(t, resp.Choices)

	// The structured-output contract guarantees the content parses and matches.
	var out struct {
		Country string `json:"country"`
		Capital string `json:"capital"`
	}
	require.NoError(t, json.Unmarshal([]byte(resp.Choices[0].Content), &out),
		"structured output must be valid JSON")
	assert.Contains(t, strings.ToLower(out.Capital), "paris")
}

func TestWithStreaming(t *testing.T) {
	ctx := t.Context()

	// Use streaming-optimized client that avoids httprr interference
	llm := newStreamingTestClient(t)

	parts := []llms.ContentPart{
		llms.TextContent{Text: "How many feet are in a nautical mile?"},
	}
	content := []llms.MessageContent{
		{
			Role:  llms.ChatMessageTypeHuman,
			Parts: parts,
		},
	}

	var (
		sb         strings.Builder
		streamDone bool
	)
	resp, err := llm.GenerateContent(ctx, content,
		llms.WithStreamingFunc(func(_ context.Context, chunk streaming.Chunk) error {
			switch chunk.Type { //nolint:exhaustive
			case streaming.ChunkTypeText:
				sb.WriteString(chunk.Content)
			case streaming.ChunkTypeDone:
				streamDone = true
			default:
				// skip other chunks
			}
			return nil
		}))

	require.NoError(t, err)

	assert.True(t, streamDone)
	assert.NotEmpty(t, resp.Choices)
	c1 := resp.Choices[0]
	assert.Regexp(t, "feet", strings.ToLower(c1.Content))
	assert.Regexp(t, "feet", strings.ToLower(sb.String()))
}

func TestWithKeepAlive(t *testing.T) {
	ctx := t.Context()

	llm := newTestClient(t, WithKeepAlive("1m"))

	parts := []llms.ContentPart{
		llms.TextContent{Text: "How many feet are in a nautical mile?"},
	}
	content := []llms.MessageContent{
		{
			Role:  llms.ChatMessageTypeHuman,
			Parts: parts,
		},
	}

	resp, err := llm.GenerateContent(ctx, content)
	require.NoError(t, err)

	assert.NotEmpty(t, resp.Choices)
	c1 := resp.Choices[0]
	assert.Regexp(t, "feet", strings.ToLower(c1.Content))
}

func TestWithPullModel(t *testing.T) {
	ctx := t.Context()

	// This test verifies the WithPullModel option works correctly.
	// It uses a model that's likely already available locally (gemma3:1b)
	// to avoid expensive downloads during regular test runs.

	// Use newTestClient to get httprr support
	llm := newTestClient(t, WithPullModel())

	parts := []llms.ContentPart{
		llms.TextContent{Text: "Say hello"},
	}
	content := []llms.MessageContent{
		{
			Role:  llms.ChatMessageTypeHuman,
			Parts: parts,
		},
	}

	// The model should be pulled automatically before generating content
	resp, err := llm.GenerateContent(ctx, content)
	require.NoError(t, err)

	assert.NotEmpty(t, resp.Choices)
	c1 := resp.Choices[0]
	assert.NotEmpty(t, c1.Content)
}

func TestCreateEmbedding(t *testing.T) {
	ctx := t.Context()

	// Use the embedding-specific test client
	llm := newEmbeddingTestClient(t)

	// Test single embedding
	embeddings, err := llm.CreateEmbedding(ctx, []string{"Hello, world!"})

	// Skip if the model is not found
	if err != nil && strings.Contains(err.Error(), "model") && strings.Contains(err.Error(), "not found") {
		t.Skipf("Embedding model not found: %v. Try running 'ollama pull nomic-embed-text' first", err)
	}

	require.NoError(t, err)
	assert.Len(t, embeddings, 1)
	assert.NotEmpty(t, embeddings[0])

	// Verify embedding has correct dimension (should be > 0)
	assert.Greater(t, len(embeddings[0]), 0, "Embedding should have non-zero dimensions")

	// Test multiple embeddings
	texts := []string{
		"The quick brown fox jumps over the lazy dog",
		"Machine learning is a subset of artificial intelligence",
		"Ollama makes it easy to run large language models locally",
	}
	embeddings, err = llm.CreateEmbedding(ctx, texts)
	require.NoError(t, err)
	assert.Len(t, embeddings, len(texts))
	for i, emb := range embeddings {
		assert.NotEmpty(t, emb, "Embedding %d should not be empty", i)
		assert.Greater(t, len(emb), 0, "Embedding %d should have non-zero dimensions", i)
	}
}

func TestWithPullTimeout(t *testing.T) {
	ctx := t.Context()

	if testing.Short() {
		t.Skip("Skipping pull timeout test in short mode")
	}

	// This test only works in recording mode (timeout behavior cannot be replayed)
	// Skip if httprr file doesn't exist
	httprr.SkipIfNoCredentialsAndRecordingMissing(t)

	rr := httprr.OpenForTest(t, http.DefaultTransport)
	defer rr.Close()

	if !rr.Recording() {
		t.Skip("Skipping pull timeout test when not recording (timeout behavior cannot be replayed)")
	}

	// Scrub dynamic headers
	rr.ScrubReq(func(req *http.Request) error {
		req.Header.Del("Authorization")
		return nil
	})

	// Use a very short timeout that should fail for any real model pull
	llm := newTestClient(t,
		WithModel("llama2:70b"), // Large model that would take time to download
		WithPullModel(),
		WithPullTimeout(50*time.Millisecond), // Extremely short timeout
	)

	parts := []llms.ContentPart{
		llms.TextContent{Text: "Say hello"},
	}
	content := []llms.MessageContent{
		{
			Role:  llms.ChatMessageTypeHuman,
			Parts: parts,
		},
	}

	// This should fail with a timeout error
	_, err := llm.GenerateContent(ctx, content)

	if err == nil {
		t.Fatal("Expected error due to pull timeout, but got none")
	}
	if !strings.Contains(err.Error(), "deadline exceeded") {
		t.Fatalf("Expected timeout error, got: %v", err)
	}
}

const ollamaSOSchema = `{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}`

func newUnitLLM(t *testing.T) *LLM {
	t.Helper()
	// New builds the client without contacting the server, so this is offline.
	llm, err := New(WithModel("gemma3:1b"))
	require.NoError(t, err)
	return llm
}

func applyOpts(callOpts ...llms.CallOption) llms.CallOptions {
	var o llms.CallOptions
	for _, opt := range callOpts {
		opt(&o)
	}
	return o
}

func TestResolveFormat(t *testing.T) {
	t.Parallel()

	t.Run("default has no schema format", func(t *testing.T) {
		t.Parallel()
		llm := newUnitLLM(t)
		got, err := llm.resolveFormat(applyOpts())
		require.NoError(t, err)
		assert.Equal(t, `""`, string(got))
	})

	t.Run("JSONMode is the legacy json string", func(t *testing.T) {
		t.Parallel()
		llm := newUnitLLM(t)
		got, err := llm.resolveFormat(applyOpts(llms.WithJSONMode()))
		require.NoError(t, err)
		assert.Equal(t, `"json"`, string(got))
	})

	t.Run("structured output sends the raw schema", func(t *testing.T) {
		t.Parallel()
		llm := newUnitLLM(t)
		got, err := llm.resolveFormat(applyOpts(
			llms.WithStructuredOutput(llms.StructuredOutputConfig{Name: "s", Schema: json.RawMessage(ollamaSOSchema)}),
		))
		require.NoError(t, err)
		// The schema goes on the wire verbatim as a JSON object, not a string.
		assert.JSONEq(t, ollamaSOSchema, string(got))
	})

	t.Run("the cloud gets the empty format whatever was asked", func(t *testing.T) {
		t.Parallel()
		for _, server := range []string{CloudURL, "https://api.ollama.com"} {
			llm, err := New(WithServerURL(server), WithModel("gpt-oss:120b"), WithFormat("json"))
			require.NoError(t, err)

			got, err := llm.resolveFormat(applyOpts(llms.WithJSONMode()))
			require.NoError(t, err)
			assert.Equal(t, `""`, string(got), server)

			_, err = llm.resolveFormat(applyOpts(
				llms.WithStructuredOutput(llms.StructuredOutputConfig{Name: "s", Schema: json.RawMessage(ollamaSOSchema)}),
			))
			var unsup *llms.ErrStructuredOutputUnsupported
			require.ErrorAs(t, err, &unsup, server)
		}
	})

	t.Run("a server that only looks like the cloud keeps JSON mode", func(t *testing.T) {
		t.Parallel()
		llm, err := New(WithServerURL("https://notollama.com"))
		require.NoError(t, err)
		got, err := llm.resolveFormat(applyOpts(llms.WithJSONMode()))
		require.NoError(t, err)
		assert.Equal(t, `"json"`, string(got))
	})

	t.Run("invalid structured config errors", func(t *testing.T) {
		t.Parallel()
		llm := newUnitLLM(t)
		// StructuredOutput set without JSONMode (manual assembly) is a config error.
		_, err := llm.resolveFormat(llms.CallOptions{
			StructuredOutput: &llms.StructuredOutputConfig{Schema: json.RawMessage(ollamaSOSchema)},
		})
		require.True(t, errors.Is(err, llms.ErrStructuredOutputConfig), "got %v", err)
	})
}

func TestCreateChatRequest_Format(t *testing.T) {
	t.Parallel()
	llm := newUnitLLM(t)

	req, err := llm.createChatRequest("gemma3:1b", nil,
		applyOpts(llms.WithStructuredOutput(llms.StructuredOutputConfig{Name: "s", Schema: json.RawMessage(ollamaSOSchema)})))
	require.NoError(t, err)
	assert.JSONEq(t, ollamaSOSchema, string(req.Format))
}

func TestValidateStructuredOutput(t *testing.T) {
	t.Parallel()
	llm := newUnitLLM(t)
	opts := applyOpts(llms.WithStructuredOutput(llms.StructuredOutputConfig{Name: "s", Schema: json.RawMessage(ollamaSOSchema)}))

	mk := func(content, reason string) *llms.ContentResponse {
		return &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: content, StopReason: reason}}}
	}

	t.Run("valid stop passes", func(t *testing.T) {
		t.Parallel()
		require.NoError(t, llm.validateStructuredOutput(opts, mk(`{"answer":"42"}`, "stop")))
	})

	t.Run("empty reason treated as final", func(t *testing.T) {
		t.Parallel()
		require.NoError(t, llm.validateStructuredOutput(opts, mk(`{"answer":"42"}`, "")))
	})

	t.Run("invalid stop fails with typed error", func(t *testing.T) {
		t.Parallel()
		err := llm.validateStructuredOutput(opts, mk(`{"answer":42}`, "stop"))
		var ve *llms.ErrStructuredOutputValidation
		require.True(t, errors.As(err, &ve), "got %v", err)
	})

	t.Run("truncated length is not validated", func(t *testing.T) {
		t.Parallel()
		require.NoError(t, llm.validateStructuredOutput(opts, mk(`{"answer":`, "length")))
	})

	t.Run("a load or unload with no answer fails the schema", func(t *testing.T) {
		t.Parallel()
		for _, reason := range []string{"load", "unload"} {
			var ve *llms.ErrStructuredOutputValidation
			require.ErrorAs(t, llm.validateStructuredOutput(opts, mk("", reason)), &ve, reason)
			assert.Equal(t, reason, ve.StopReason)
		}
	})

	t.Run("no schema is a no-op", func(t *testing.T) {
		t.Parallel()
		require.NoError(t, llm.validateStructuredOutput(applyOpts(), mk(`not json`, "stop")))
	})

	t.Run("tool-call turn is not validated against schema", func(t *testing.T) {
		t.Parallel()
		resp := &llms.ContentResponse{Choices: []*llms.ContentChoice{{
			Content:    "",
			StopReason: "stop",
			ToolCalls:  []llms.ToolCall{{ID: "1", FunctionCall: &llms.FunctionCall{Name: "f", Arguments: "{}"}}},
		}}}
		require.NoError(t, llm.validateStructuredOutput(opts, resp))
	})
}

func TestACloudModelOffloadedByALocalServerGetsNoFormat(t *testing.T) {
	t.Parallel()

	for _, model := range []string{"gpt-oss:120b-cloud", "glm-4.6:cloud"} {
		got := captureChatRequestFor(t, model, llms.WithJSONMode())
		assert.Equal(t, "", got["format"], model)

		_, err := sendChatRequest(t, model, llms.WithStructuredOutput(
			llms.StructuredOutputConfig{Name: "s", Schema: json.RawMessage(ollamaSOSchema)}))
		var unsup *llms.ErrStructuredOutputUnsupported
		require.ErrorAs(t, err, &unsup, model)
	}

	assert.Equal(t, "json", captureChatRequestFor(t, "gpt-oss:120b", llms.WithJSONMode())["format"],
		"a model the local server runs itself keeps JSON mode")
}

func TestAnLLMWithNoServerAddressTreatsItsModelAsLocal(t *testing.T) {
	t.Parallel()

	o := &LLM{}
	for model, want := range map[string]string{
		"gpt-oss:120b":       `"json"`,
		"gpt-oss:120b-cloud": `""`,
	} {
		format, err := o.resolveFormat(llms.CallOptions{Model: &model, JSONMode: true})
		require.NoError(t, err, model)
		assert.Equal(t, want, string(format), model)
	}
}

func TestTheCloudDropWarningReachesTheResponse(t *testing.T) {
	t.Parallel()

	for model, want := range map[string]int{"gpt-oss:120b-cloud": 1, "gpt-oss:120b": 0} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			w.Header().Set("Content-Type", "application/x-ndjson")
			_, _ = w.Write([]byte(`{"model":"m","message":{"role":"assistant","content":"{}"},"done":true,"done_reason":"stop"}` + "\n"))
		}))
		llm, err := New(WithServerURL(srv.URL), WithModel(model))
		require.NoError(t, err)
		resp, err := llm.GenerateContent(t.Context(),
			[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, llms.WithJSONMode())
		srv.Close()
		require.NoError(t, err)

		var drops int
		for _, w := range resp.Warnings {
			if w.Option == "WithJSONMode" && w.Kind == llms.WarningDrop {
				drops++
			}
		}
		assert.Equal(t, want, drops, model)
	}
}

func TestALoadOnlyAnswerToASchemaRequestIsNotASuccess(t *testing.T) {
	t.Parallel()

	schema := llms.WithStructuredOutput(llms.StructuredOutputConfig{Name: "answer", Schema: json.RawMessage(ollamaSOSchema)})
	for _, tc := range []struct {
		name     string
		messages []llms.MessageContent
		opts     []llms.CallOption
		fails    bool
	}{
		{
			name:     "a schema request the server only loaded the model for",
			messages: []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "question")},
			opts:     []llms.CallOption{schema},
			fails:    true,
		},
		{name: "a request without messages still just loads the model", opts: []llms.CallOption{schema}},
		{name: "a request without a schema is left as it was", messages: []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "question")}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				w.Header().Set("Content-Type", "application/x-ndjson")
				_, _ = io.WriteString(w, `{"model":"llama3","message":{"role":"assistant","content":""},`+
					`"done":true,"done_reason":"load"}`+"\n")
			}))
			t.Cleanup(srv.Close)
			llm, err := New(WithServerURL(srv.URL), WithModel("llama3"))
			require.NoError(t, err)

			resp, err := llm.GenerateContent(t.Context(), tc.messages, tc.opts...)
			require.NotNil(t, resp, "the response comes back either way")
			assert.Equal(t, "load", resp.Choices[0].StopReason)
			if !tc.fails {
				require.NoError(t, err)
				return
			}
			var validation *llms.ErrStructuredOutputValidation
			require.ErrorAs(t, err, &validation)
			assert.Equal(t, "load", validation.StopReason)
		})
	}
}
