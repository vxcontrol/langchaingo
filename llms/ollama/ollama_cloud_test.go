package ollama

import (
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/json"
	"encoding/pem"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/vxcontrol/langchaingo/httputil"
	"github.com/vxcontrol/langchaingo/internal/httprr"
	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/streaming"
	"github.com/vxcontrol/langchaingo/llms/structuredoutput"
	"golang.org/x/crypto/ssh"
)

// removeTimestampTransport removes 'ts' query parameter before passing to httprr.
// This is needed because Ollama adds dynamic timestamp for cloud auth.
type removeTimestampTransport struct {
	base http.RoundTripper
}

func (t *removeTimestampTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	// Clone request to avoid modifying original
	clonedReq := req.Clone(req.Context())

	// Remove ts query parameter
	q := clonedReq.URL.Query()
	q.Del("ts")
	clonedReq.URL.RawQuery = q.Encode()

	return t.base.RoundTrip(clonedReq)
}

// ensureSigningKey gives a replay a throwaway key when the developer has none:
// the signature rides only in the Authorization header, which the recordings
// scrub, so any key replays them.
func ensureSigningKey(t *testing.T, recording bool) {
	t.Helper()

	if home, err := os.UserHomeDir(); err == nil {
		if _, err := os.Stat(filepath.Join(home, ".ollama", "id_ed25519")); err == nil {
			return
		}
	}
	if recording {
		t.Skip("no ~/.ollama/id_ed25519: recording against ollama.com needs the account's signing key")
	}

	_, key, err := ed25519.GenerateKey(rand.Reader)
	require.NoError(t, err)
	block, err := ssh.MarshalPrivateKey(key, "")
	require.NoError(t, err)
	home := t.TempDir()
	require.NoError(t, os.MkdirAll(filepath.Join(home, ".ollama"), 0o700))
	require.NoError(t, os.WriteFile(filepath.Join(home, ".ollama", "id_ed25519"), pem.EncodeToMemory(block), 0o600))
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
}

// newCloudTestClient creates a test client configured for Ollama Cloud
func newCloudTestClient(t *testing.T, extra ...Option) *LLM {
	t.Helper()

	// Check for required credentials and skip if not available
	httprr.SkipIfNoCredentialsAndRecordingMissing(t, "OLLAMA_API_KEY")

	// Set up httprr for recording/replaying HTTP interactions
	rr := httprr.OpenForTest(t, httputil.DefaultTransport)
	ensureSigningKey(t, rr.Recording())

	// Scrub dynamic headers
	rr.ScrubReq(func(req *http.Request) error {
		// Remove Authorization header to avoid leaking API key in recordings
		req.Header.Del("Authorization")
		return nil
	})

	// Wrap httprr client transport to remove ts parameter
	// This ensures consistent httprr matching across recordings and replays
	baseClient := rr.Client()
	wrappedClient := &http.Client{
		Transport: &removeTimestampTransport{
			base: baseClient.Transport,
		},
		Timeout:       baseClient.Timeout,
		CheckRedirect: baseClient.CheckRedirect,
		Jar:           baseClient.Jar,
	}

	// Use Ollama Cloud URL
	serverURL := CloudURL
	if rr.Recording() {
		if envURL := os.Getenv("OLLAMA_CLOUD_URL"); envURL != "" {
			serverURL = envURL
		}
	}

	// Get API key from environment
	apiKey := os.Getenv("OLLAMA_API_KEY")

	// Default cloud model for testing
	cloudModel := "gpt-oss:120b"
	if envModel := os.Getenv("OLLAMA_CLOUD_MODEL"); envModel != "" {
		cloudModel = envModel
	}

	opts := append([]Option{
		WithServerURL(serverURL),
		WithAPIKey(apiKey),
		WithHTTPClient(wrappedClient),
		WithModel(cloudModel),
	}, extra...)

	c, err := New(opts...)
	require.NoError(t, err)
	return c
}

func TestCloudGenerateContent(t *testing.T) {
	ctx := context.Background()

	llm := newCloudTestClient(t)

	testCases := []struct {
		name     string
		prompt   string
		validate func(t *testing.T, content string)
	}{
		{
			name:   "simple question",
			prompt: "What is the capital of France?",
			validate: func(t *testing.T, content string) {
				assert.Regexp(t, "(?i)paris", content)
			},
		},
		{
			name:   "math question",
			prompt: "What is 15 multiplied by 7?",
			validate: func(t *testing.T, content string) {
				assert.Regexp(t, "105", content)
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			parts := []llms.ContentPart{
				llms.TextContent{Text: tc.prompt},
			}
			content := []llms.MessageContent{
				{
					Role:  llms.ChatMessageTypeHuman,
					Parts: parts,
				},
			}

			resp, err := llm.GenerateContent(ctx, content)
			require.NoError(t, err)
			require.NotEmpty(t, resp.Choices)

			c1 := resp.Choices[0]
			tc.validate(t, c1.Content)
		})
	}
}

func TestCloudStreaming(t *testing.T) {
	ctx := context.Background()

	llm := newCloudTestClient(t)

	parts := []llms.ContentPart{
		llms.TextContent{Text: "Count from 1 to 5"},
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
	assert.True(t, streamDone, "Stream should be marked as done")
	assert.NotEmpty(t, resp.Choices)

	c1 := resp.Choices[0]
	streamedContent := sb.String()

	assert.NotEmpty(t, c1.Content)
	assert.NotEmpty(t, streamedContent)
	assert.Equal(t, c1.Content, streamedContent, "Streamed content should match final response")
}

func TestCloudToolCall(t *testing.T) {
	ctx := context.Background()

	llm := newCloudTestClient(t)

	parts := []llms.ContentPart{
		llms.TextContent{Text: "What's the weather like in San Francisco?"},
	}
	content := []llms.MessageContent{
		{
			Role:  llms.ChatMessageTypeHuman,
			Parts: parts,
		},
	}

	toolOption := llms.WithTools([]llms.Tool{{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        "getWeather",
			Description: "Get the current weather for a location.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"location": map[string]any{
						"type":        "string",
						"description": "The city and state, e.g. San Francisco, CA",
					},
				},
				"required": []string{"location"},
			},
		},
	}})

	resp, err := llm.GenerateContent(ctx, content, toolOption)
	require.NoError(t, err)
	require.NotEmpty(t, resp.Choices)

	c1 := resp.Choices[0]

	// The model should either call the tool or provide a text response
	if len(c1.ToolCalls) > 0 {
		t1 := c1.ToolCalls[0]
		assert.Equal(t, "getWeather", t1.FunctionCall.Name)

		// Continue conversation with tool response
		content = append(content, llms.MessageContent{
			Role:  llms.ChatMessageTypeAI,
			Parts: []llms.ContentPart{llms.TextPartWithReasoning(c1.Content, c1.Reasoning), t1},
		}, llms.MessageContent{
			Role: llms.ChatMessageTypeTool,
			Parts: []llms.ContentPart{
				llms.ToolCallResponse{
					ToolCallID: t1.ID,
					Name:       t1.FunctionCall.Name,
					Content:    `{"temperature": 72, "condition": "sunny"}`,
				},
			},
		})

		resp, err = llm.GenerateContent(ctx, content, toolOption)
		require.NoError(t, err)
		require.NotEmpty(t, resp.Choices)

		c2 := resp.Choices[0]
		assert.NotEmpty(t, c2.Content)
		assert.Regexp(t, "(?i)(72|sunny|weather)", c2.Content)
	} else {
		// Model chose to respond without calling tool
		assert.NotEmpty(t, c1.Content)
	}
}

func TestCloudJSONMode(t *testing.T) {
	ctx := context.Background()

	llm := newCloudTestClient(t)

	parts := []llms.ContentPart{
		llms.TextContent{Text: "List three colors in JSON format with a 'colors' array."},
	}
	content := []llms.MessageContent{
		{
			Role:  llms.ChatMessageTypeHuman,
			Parts: parts,
		},
	}

	resp, err := llm.GenerateContent(ctx, content, llms.WithJSONMode())
	require.NoError(t, err)
	require.NotEmpty(t, resp.Choices)
	require.Len(t, resp.Warnings, 1)
	assert.Equal(t, llms.WarningDrop, resp.Warnings[0].Kind)
	assert.Equal(t, "WithJSONMode", resp.Warnings[0].Option)

	c1 := resp.Choices[0]
	assert.NotEmpty(t, c1.Content)

	// Verify the response contains JSON structure
	responseText := strings.TrimSpace(c1.Content)
	assert.Contains(t, responseText, "{")
	assert.Contains(t, responseText, "}")
	assert.Contains(t, responseText, "colors")
}

type refusingTransport struct{ t *testing.T }

func (r refusingTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	r.t.Errorf("no request may leave for %s", req.URL)
	return nil, http.ErrHandlerTimeout
}

func TestCloudRefusesAStructuredOutputSchema(t *testing.T) {
	t.Parallel()

	schema := json.RawMessage(`{"type":"object","properties":{"capital":{"type":"string"}},"required":["capital"]}`)
	for _, model := range []string{"glm-5.2", "kimi-k2.5", "gpt-oss:120b"} {
		llm, err := New(WithServerURL(CloudURL), WithModel(model),
			WithHTTPClient(&http.Client{Transport: refusingTransport{t: t}}))
		require.NoError(t, err)

		_, err = llm.GenerateContent(context.Background(),
			[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "capital of France")},
			llms.WithStructuredOutput(llms.StructuredOutputConfig{Name: "capital", Schema: schema}))

		var unsup *llms.ErrStructuredOutputUnsupported
		require.ErrorAs(t, err, &unsup, model)
	}
}

func TestCloudStructuredOutputFallback(t *testing.T) {
	schema := json.RawMessage(`{"type":"object","properties":{` +
		`"city":{"type":"string"},` +
		`"population_millions":{"type":"number"},` +
		`"landmarks":{"type":"array","minItems":2,"maxItems":3,"items":{"type":"object","properties":{` +
		`"name":{"type":"string"},"kind":{"type":"string","enum":["museum","monument","park","church","other"]}},` +
		`"required":["name","kind"],"additionalProperties":false}}},` +
		`"required":["city","population_millions","landmarks"],"additionalProperties":false}`)

	for _, stream := range []bool{false, true} {
		name, cached := "non-streaming", 48
		if stream {
			name, cached = "streaming", 224
		}
		t.Run(name, func(t *testing.T) {
			llm := newCloudTestClient(t, WithCloudStructuredOutputFallback())

			opts := []llms.CallOption{llms.WithStructuredOutput(llms.StructuredOutputConfig{Name: "city", Schema: schema})}
			var streamed strings.Builder
			if stream {
				opts = append(opts, llms.WithStreamingFunc(func(_ context.Context, chunk streaming.Chunk) error {
					if chunk.Type == streaming.ChunkTypeText {
						streamed.WriteString(chunk.Content)
					}
					return nil
				}))
			}

			resp, err := llm.GenerateContent(context.Background(), []llms.MessageContent{
				llms.TextParts(llms.ChatMessageTypeSystem, "You are a travel guide. Answer in Markdown with headings."),
				llms.TextParts(llms.ChatMessageTypeHuman, "Describe Paris briefly."),
			}, opts...)
			require.NoError(t, err, "the answer must validate against the schema")
			require.Len(t, resp.Choices, 1)
			assert.Equal(t, cached, resp.Choices[0].GenerationInfo["CacheReadInputTokens"])

			var answer struct {
				City      string `json:"city"`
				Landmarks []struct {
					Name string `json:"name"`
				} `json:"landmarks"`
			}
			require.NoError(t, json.Unmarshal([]byte(resp.Choices[0].Content), &answer))
			assert.Equal(t, "Paris", answer.City)
			assert.NotEmpty(t, answer.Landmarks)
			if stream {
				assert.Equal(t, resp.Choices[0].Content, structuredoutput.UnwrapFencedJSON(strings.TrimSpace(streamed.String())))
			}

			require.Len(t, resp.Warnings, 1)
			assert.Equal(t, llms.WarningSubstitute, resp.Warnings[0].Kind)
			assert.Equal(t, "WithStructuredOutput", resp.Warnings[0].Option)
		})
	}
}

func TestCloudWithOptions(t *testing.T) {
	ctx := context.Background()

	testCases := []struct {
		name        string
		opts        []llms.CallOption
		prompt      string
		minTokens   int
		expectShort bool
	}{
		{
			name: "temperature variation",
			opts: []llms.CallOption{
				llms.WithTemperature(0.1), // Very low temperature for deterministic output
			},
			prompt:    "Say hello",
			minTokens: 1,
		},
		{
			name: "seed for reproducibility",
			opts: []llms.CallOption{
				llms.WithSeed(42),
				llms.WithTemperature(0.7),
			},
			prompt:    "Pick a random number between 1 and 10",
			minTokens: 1,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			llm := newCloudTestClient(t)

			parts := []llms.ContentPart{
				llms.TextContent{Text: tc.prompt},
			}
			content := []llms.MessageContent{
				{
					Role:  llms.ChatMessageTypeHuman,
					Parts: parts,
				},
			}

			resp, err := llm.GenerateContent(ctx, content, tc.opts...)
			require.NoError(t, err)
			require.NotEmpty(t, resp.Choices)

			c1 := resp.Choices[0]
			assert.NotEmpty(t, c1.Content)

			if tc.minTokens > 0 {
				tokenCount := len(strings.Fields(c1.Content))
				assert.GreaterOrEqual(t, tokenCount, tc.minTokens)
			}
		})
	}
}
