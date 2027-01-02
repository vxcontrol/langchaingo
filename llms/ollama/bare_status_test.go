package ollama

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

func answeringWith(t *testing.T, status int, body string) *LLM {
	t.Helper()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(srv.Close)
	llm, err := New(WithServerURL(srv.URL), WithModel("llama3"))
	require.NoError(t, err)
	return llm
}

var human = []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}

func TestARefusalWithoutABodyIsNoEmptyAnswer(t *testing.T) {
	t.Parallel()

	for _, status := range []int{400, 403, 404, 429, 500, 502, 503, 504} {
		resp, err := answeringWith(t, status, "").GenerateContent(t.Context(), human)
		var refusal api.StatusError
		require.ErrorAs(t, err, &refusal, "%d", status)
		assert.Equal(t, status, refusal.StatusCode)
		assert.Nil(t, resp)
	}
	_, err := answeringWith(t, http.StatusUnauthorized, "").GenerateContent(t.Context(), human)
	var unauthorized api.AuthorizationError
	require.ErrorAs(t, err, &unauthorized)

	_, err = answeringWith(t, http.StatusBadGateway, "<html>bad gateway</html>").GenerateContent(t.Context(), human)
	require.ErrorContains(t, err, "<html>bad gateway</html>", "words that came are kept")
}

func TestTheCallbackAndTheAnswerNameACallTheSame(t *testing.T) {
	t.Parallel()

	for name, id := range map[string]string{"the server's id": `"id":"call_b0ciu1nm",`, "a server without ids": ""} {
		frame := `{"message":{"role":"assistant","tool_calls":[{` + id + `"function":{"index":0,"name":"look","arguments":{}}},` +
			`{"function":{"index":0,"name":"look","arguments":{}}}]},"done":true}` + "\n"
		var heard []string
		resp, err := answeringWith(t, http.StatusOK, frame).GenerateContent(t.Context(), human,
			llms.WithStreamingFunc(func(_ context.Context, chunk streaming.Chunk) error {
				if chunk.Type == streaming.ChunkTypeToolCall {
					heard = append(heard, chunk.ToolCall.ID)
				}
				return nil
			}))
		require.NoError(t, err)

		calls := resp.Choices[0].ToolCalls
		require.Len(t, calls, 2)
		assert.Equal(t, heard, []string{calls[0].ID, calls[1].ID}, name)
		assert.NotEqual(t, calls[0].ID, calls[1].ID, name)
		assert.NotEmpty(t, calls[0].ID, name)
		if id != "" {
			assert.Equal(t, "call_b0ciu1nm", calls[0].ID)
		}
	}
}

func TestTagsQuotedInAnAnswerStayInIt(t *testing.T) {
	t.Parallel()

	const quoted = `{"prompt":"<think>your plan</think>"}`
	frame := func(field, text string, tail string) string {
		value, _ := json.Marshal(text)
		return `{"message":{"role":"assistant","` + field + `":` + string(value) + `}` + tail + "}\n"
	}
	answer := frame("thinking", "I quote it", "") + frame("content", quoted, `,"done":true,"done_reason":"stop"`)
	resp, err := answeringWith(t, http.StatusOK, answer).GenerateContent(t.Context(), human)
	require.NoError(t, err)
	assert.Equal(t, quoted, resp.Choices[0].Content)
	assert.Equal(t, "I quote it", resp.Choices[0].Reasoning.Content)

	var heard string
	_, err = answeringWith(t, http.StatusOK, answer).GenerateContent(t.Context(), human,
		llms.WithStreamingFunc(func(_ context.Context, chunk streaming.Chunk) error {
			heard += chunk.Content
			return nil
		}))
	require.NoError(t, err)
	assert.Equal(t, quoted, heard)

	var said, thought string
	_, err = answeringWith(t, http.StatusOK,
		frame("thinking", "I quote it", "")+frame("content", "<think>your plan</think> goes first", `,"done":true,"done_reason":"stop"`)).
		GenerateContent(t.Context(), human, llms.WithStreamingFunc(func(_ context.Context, chunk streaming.Chunk) error {
			said += chunk.Content
			if chunk.Reasoning != nil {
				thought += chunk.Reasoning.Content
			}
			return nil
		}))
	require.NoError(t, err)
	assert.Equal(t, "<think>your plan</think> goes first", said)
	assert.Equal(t, "I quote it", thought)

	resp, err = answeringWith(t, http.StatusOK, frame("content", "<think>First I list the ports, then", `,"done":true,"done_reason":"length"`)).
		GenerateContent(t.Context(), human)
	require.NoError(t, err)
	assert.Empty(t, resp.Choices[0].Content, "a thought cut by the limit is no answer")
	assert.Equal(t, "First I list the ports, then", resp.Choices[0].Reasoning.Content)

	resp, err = answeringWith(t, http.StatusOK, frame("content", "<think>First I list the ports, then", "")).
		GenerateContent(t.Context(), human, llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))
	require.NoError(t, err)
	assert.Empty(t, resp.Choices[0].Content, "so is one the server stopped without a last frame")
	assert.Equal(t, "First I list the ports, then", resp.Choices[0].Reasoning.Content)
}

func TestASchemaThatIsTrueIsSentAsAnOpenOne(t *testing.T) {
	t.Parallel()

	var sent string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		sent = string(body)
		_, _ = io.WriteString(w, `{"message":{"role":"assistant","content":"ok"},"done":true}`+"\n")
	}))
	t.Cleanup(srv.Close)
	llm, err := New(WithServerURL(srv.URL), WithModel("llama3"))
	require.NoError(t, err)
	_, err = llm.GenerateContent(t.Context(), human, llms.WithTools([]llms.Tool{{Type: "function", Function: &llms.FunctionDefinition{
		Name: "publish", Parameters: json.RawMessage(`{"type":"object","required":["channel"],"properties":{"channel":{"type":"string","required":true},"zone":{"type":"string","required":true},"area":{"type":"string","required":true},"payload":true,` +
			`"options":{"type":"object","required":true,"properties":{"extra":true,"id":{"type":"string","required":true}}},` +
			`"level":{"type":"string","required":false},"either":{"anyOf":[true,{"type":"string"}]}}}`),
	}}}))
	require.NoError(t, err)

	assert.NotContains(t, sent, `"required":true`)
	for _, want := range []string{
		`"level":{"type":"string"}`, `"payload":{}`, `"extra":{}`, `"anyOf":[{},{"type":"string"}]`, `"channel":{"type":"string"}`,
		`"required":["channel","area","options","zone"]`, `"required":["id"]`,
	} {
		assert.Contains(t, sent, want)
	}
}

func TestTheKeyIsNotSentToTheHostOfARedirect(t *testing.T) {
	t.Parallel()

	var keys []string
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		keys = append(keys, r.Header.Get("Authorization"))
		_, _ = io.WriteString(w, `{"message":{"role":"assistant","content":"ok"},"done":true}`+"\n")
	}))
	t.Cleanup(other.Close)
	moved := strings.Replace(other.URL, "127.0.0.1", "localhost", 1) + "/api/chat"
	first := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		keys = append(keys, r.Header.Get("Authorization"))
		http.Redirect(w, r, moved, http.StatusTemporaryRedirect)
	}))
	t.Cleanup(first.Close)

	llm, err := New(WithServerURL(first.URL), WithModel("llama3"), WithAPIKey("secret"))
	require.NoError(t, err)
	_, err = llm.GenerateContent(t.Context(), human)
	require.NoError(t, err)
	assert.Equal(t, []string{"Bearer secret", ""}, keys)
}

func TestTheKeyDoesNotLeaveHTTPSWithARedirect(t *testing.T) {
	t.Parallel()

	var keys []string
	plain := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		keys = append(keys, r.Header.Get("Authorization"))
		_, _ = io.WriteString(w, `{"message":{"role":"assistant","content":"ok"},"done":true}`+"\n")
	}))
	t.Cleanup(plain.Close)
	secure := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		keys = append(keys, r.Header.Get("Authorization"))
		http.Redirect(w, r, plain.URL+"/api/chat", http.StatusTemporaryRedirect)
	}))
	t.Cleanup(secure.Close)

	llm, err := New(WithServerURL(secure.URL), WithModel("llama3"), WithAPIKey("secret"), WithHTTPClient(secure.Client()))
	require.NoError(t, err)
	_, err = llm.GenerateContent(t.Context(), human)
	require.NoError(t, err)
	assert.Equal(t, []string{"Bearer secret", ""}, keys)
}

func TestTheKeyFollowsARedirectOnItsOwnHost(t *testing.T) {
	t.Parallel()

	var keys []string
	secure := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		keys = append(keys, r.Header.Get("Authorization"))
		_, _ = io.WriteString(w, `{"message":{"role":"assistant","content":"ok"},"done":true}`+"\n")
	}))
	t.Cleanup(secure.Close)
	first := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, secure.URL+"/api/chat", http.StatusPermanentRedirect)
	}))
	t.Cleanup(first.Close)

	llm, err := New(WithServerURL(first.URL), WithModel("llama3"), WithAPIKey("secret"))
	require.NoError(t, err)
	_, err = llm.GenerateContent(t.Context(), human)
	require.NoError(t, err)
	assert.Equal(t, []string{"Bearer secret"}, keys)
}

func TestAFailedPullKeepsTheSecretsOfItsAddress(t *testing.T) {
	t.Parallel()

	llm, err := New(WithServerURL("http://127.0.0.1:1/?token=secret"), WithModel("llama3"), WithPullModel())
	require.NoError(t, err)
	_, err = llm.GenerateContent(t.Context(), human)
	require.ErrorContains(t, err, "pull")
	assert.NotContains(t, err.Error(), "secret")
}
