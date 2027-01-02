package bedrock_test

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/bedrock"
)

func callAndResult(id string) []llms.MessageContent {
	return []llms.MessageContent{
		{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{
			llms.ToolCall{ID: id, Type: "function", FunctionCall: &llms.FunctionCall{Name: "lookup", Arguments: `{"q":"x"}`}},
		}},
		{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{
			llms.ToolCallResponse{ToolCallID: id, Name: "lookup", Content: "found"},
		}},
	}
}

func TestConverseWritesTheCallIDsOfAnotherVendorInTheFormBedrockTakes(t *testing.T) {
	t.Parallel()

	ids := []string{"functions.lookup:0", "functions_lookup_0", strings.Repeat("lookup-", 12), "tooluse_kZJMlvQmRJ6eAyJE5GIl7Q"}
	history := make([]llms.MessageContent, 0, 1+2*len(ids))
	history = append(history, llms.TextParts(llms.ChatMessageTypeHuman, "look it up"))
	for _, id := range ids {
		history = append(history, callAndResult(id)...)
	}

	var raw []byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, converseAnswer)
	}))
	t.Cleanup(srv.Close)
	llm := bedrockLLMAgainst(t, srv, bedrock.WithModel(converseClaude), bedrock.WithConverseAPI())
	_, err := llm.GenerateContent(t.Context(), history, llms.WithTools(lookupTools()))
	require.NoError(t, err)

	var sent struct {
		Messages []struct {
			Content []struct {
				ToolUse    struct{ ToolUseID string }
				ToolResult struct{ ToolUseID string }
			}
		}
	}
	require.NoError(t, json.Unmarshal(raw, &sent))
	seen := map[string]bool{}
	for i := range ids {
		call := sent.Messages[1+2*i].Content[0].ToolUse.ToolUseID
		assert.Regexp(t, regexp.MustCompile(`^[a-zA-Z0-9_-]{1,64}$`), call)
		assert.Equal(t, call, sent.Messages[2+2*i].Content[0].ToolResult.ToolUseID, "the result names its call")
		seen[call] = true
	}
	assert.Len(t, seen, len(ids), "two ids stay two")
	assert.True(t, seen["tooluse_kZJMlvQmRJ6eAyJE5GIl7Q"], "an id of Bedrock's own is not touched")
}

func TestConverseLooksPastASystemMessageInsideATurn(t *testing.T) {
	t.Parallel()

	two := llms.MessageContent{Role: llms.ChatMessageTypeAI, Parts: append(
		callAndResult("a")[0].Parts, callAndResult("b")[0].Parts...)}
	rules := llms.TextParts(llms.ChatMessageTypeSystem, "be brief")
	ask := llms.TextParts(llms.ChatMessageTypeHuman, "look it up")

	assert.Equal(t, []string{"user text", "assistant toolUse toolUse", "user toolResult toolResult"},
		converseTurnsOnTheWire(t, converseClaude, []llms.MessageContent{
			ask, two, callAndResult("a")[1], rules, callAndResult("b")[1],
		}))
	assert.Equal(t, []string{"user text", "assistant text toolUse", "user toolResult"},
		converseTurnsOnTheWire(t, converseClaude, []llms.MessageContent{
			ask, llms.TextParts(llms.ChatMessageTypeAI, "one moment"), rules, callAndResult("a")[0], callAndResult("a")[1],
		}))
}

func TestOneCallIsOneRequestToBedrock(t *testing.T) {
	requests := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		requests++
		w.WriteHeader(http.StatusInternalServerError)
	}))
	t.Cleanup(srv.Close)
	t.Setenv("AWS_ENDPOINT_URL_BEDROCK_RUNTIME", srv.URL)
	t.Setenv("AWS_REGION", "us-east-1")
	t.Setenv("AWS_ACCESS_KEY_ID", "unit")
	t.Setenv("AWS_SECRET_ACCESS_KEY", "test")

	llm, err := bedrock.New(bedrock.WithModel(converseClaude), bedrock.WithConverseAPI())
	require.NoError(t, err)
	_, err = llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")})
	require.Error(t, err)
	assert.Equal(t, 1, requests)
}

func TestCredentialsAreAskedForAgainAfterAPassingFailure(t *testing.T) {
	asked := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		if !strings.Contains(string(body), "AssumeRoleWithWebIdentity") {
			_, _ = io.WriteString(w, `{"output":{"message":{"role":"assistant","content":[{"text":"ok"}]}},"stopReason":"end_turn","usage":{}}`)
			return
		}
		if asked++; asked == 1 {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		_, _ = io.WriteString(w, `<AssumeRoleWithWebIdentityResponse><AssumeRoleWithWebIdentityResult><Credentials><AccessKeyId>unit</AccessKeyId>`+
			`<SecretAccessKey>test</SecretAccessKey><SessionToken>s</SessionToken><Expiration>2099-01-01T00:00:00Z</Expiration></Credentials>`+
			`</AssumeRoleWithWebIdentityResult></AssumeRoleWithWebIdentityResponse>`)
	}))
	t.Cleanup(srv.Close)
	token := filepath.Join(t.TempDir(), "token")
	require.NoError(t, os.WriteFile(token, []byte("web-identity"), 0o600))
	for name, value := range map[string]string{
		"AWS_ENDPOINT_URL_STS": srv.URL, "AWS_ENDPOINT_URL_BEDROCK_RUNTIME": srv.URL, "AWS_REGION": "us-east-1",
		"AWS_ROLE_ARN":                "arn:aws:iam::123456789012:role/unit",
		"AWS_WEB_IDENTITY_TOKEN_FILE": token, "AWS_ACCESS_KEY_ID": "", "AWS_SECRET_ACCESS_KEY": "", "AWS_PROFILE": "",
		"AWS_CONFIG_FILE": token + ".none", "AWS_SHARED_CREDENTIALS_FILE": token + ".none",
	} {
		t.Setenv(name, value)
	}

	llm, err := bedrock.New(bedrock.WithModel(converseClaude), bedrock.WithConverseAPI())
	require.NoError(t, err)
	_, err = llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")})
	require.NoError(t, err)
	assert.Equal(t, 2, asked)
}
