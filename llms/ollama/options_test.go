package ollama

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
)

func TestNewReturnsTheErrorOfAnUnreadableOption(t *testing.T) {
	t.Parallel()

	for name, opt := range map[string]Option{
		"a server without a scheme": WithServerURL("192.168.1.5:11434"),
		"a server with a bad port":  WithServerURL("http://ollama:port"),
		"a keep alive of no unit":   WithKeepAlive("20 minutes"),
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			llm, err := New(opt, WithModel("qwen3.5"))
			require.Error(t, err)
			assert.Nil(t, llm)
		})
	}
}

func TestKeepAliveTakesEveryFormOllamaDocuments(t *testing.T) {
	t.Parallel()

	for given, want := range map[string]any{"20m": "20m0s", "30": "30s", "0": "0s", "-1": -1.0, "-1m": -1.0} {
		t.Run(given, func(t *testing.T) {
			t.Parallel()

			var body map[string]any
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/api/chat" {
					assert.NoError(t, json.NewDecoder(r.Body).Decode(&body))
				}
				_, _ = w.Write([]byte(`{"model":"qwen3.5","message":{"role":"assistant","content":"hi"},"done":true,"done_reason":"stop"}`))
			}))
			defer server.Close()

			llm, err := New(WithServerURL(server.URL), WithModel("qwen3.5"), WithKeepAlive(given))
			require.NoError(t, err)
			_, err = llms.GenerateFromSinglePrompt(t.Context(), llm, "hello")
			require.NoError(t, err)
			assert.Equal(t, want, body["keep_alive"])
		})
	}
}
