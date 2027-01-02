package llms_test

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/anthropic"
	"github.com/vxcontrol/langchaingo/llms/bedrock"
	"github.com/vxcontrol/langchaingo/llms/ollama"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

func markedConversation() []llms.MessageContent {
	return []llms.MessageContent{
		{Role: llms.ChatMessageTypeSystem, Parts: []llms.ContentPart{
			anthropic.WithCacheControl(llms.TextPart("Report the code word."), anthropic.EphemeralCacheOneHour()),
		}},
		{Role: llms.ChatMessageTypeHuman, Parts: []llms.ContentPart{
			bedrock.WithCacheControl(llms.TextPart("The code word is kestrel."), bedrock.EphemeralCache()),
			llms.TextPart("What is it?"),
		}},
	}
}

func TestAConversationWithCacheMarkersSurvivesJSON(t *testing.T) {
	t.Parallel()

	saved := append(markedConversation(), llms.MessageContent{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{
		anthropic.WithCacheControl(llms.TextContent{Text: "kestrel", Reasoning: &reasoning.ContentReasoning{Content: "easy"}}, nil),
		anthropic.WithCacheControl(llms.BinaryPart("image/png", []byte("png")), anthropic.EphemeralCache()),
	}})
	raw, err := json.Marshal(saved)
	require.NoError(t, err)
	var loaded []llms.MessageContent
	require.NoError(t, json.Unmarshal(raw, &loaded))

	saved[2].Parts[0] = saved[2].Parts[0].(llms.CachedContent).ContentPart
	assert.Equal(t, saved, loaded)
}

func TestADoorWithoutCacheMarkersSendsTheMarkedText(t *testing.T) {
	t.Parallel()

	open := map[string]func(t *testing.T, url string) llms.Model{
		"ollama": func(t *testing.T, url string) llms.Model {
			t.Helper()
			llm, err := ollama.New(ollama.WithServerURL(url), ollama.WithModel("qwen3.5"))
			require.NoError(t, err)
			return llm
		},
	}
	for name, door := range errorDoors {
		open[name] = door.open
	}
	for name, door := range open {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			var sent string
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if raw, _ := io.ReadAll(r.Body); len(raw) > len(sent) {
					sent = string(raw)
				}
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusBadRequest)
				_, _ = w.Write([]byte(`{"error":"refused"}`))
			}))
			defer server.Close()

			messages := markedConversation()
			_, err := door(t, server.URL).GenerateContent(t.Context(), messages)
			require.Error(t, err)
			for _, text := range []string{"Report the code word.", "The code word is kestrel.", "What is it?"} {
				assert.Contains(t, sent, text)
			}
			assert.Equal(t, name == "anthropic", strings.Contains(sent, `"cache_control"`))
			assert.Equal(t, markedConversation(), messages, "the caller's messages stay as they are")
		})
	}
}
