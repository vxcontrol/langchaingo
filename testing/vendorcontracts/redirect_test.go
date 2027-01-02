package vendorcontracts

import (
	"context"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/anthropic"
	"github.com/vxcontrol/langchaingo/llms/googleai"
	"github.com/vxcontrol/langchaingo/llms/huggingface"
	"github.com/vxcontrol/langchaingo/llms/mistral"
	"github.com/vxcontrol/langchaingo/llms/ollama"
	"github.com/vxcontrol/langchaingo/llms/openai"
)

func TestEveryDoorKeepsItsKeyOnItsOwnHost(t *testing.T) {
	const key = "unit-test-secret"

	doors := map[string]func(base string) (llms.Model, error){
		"openai": func(base string) (llms.Model, error) {
			return openai.New(openai.WithToken(key), openai.WithModel("gpt-5.5"), openai.WithBaseURL(base))
		},
		"azure": func(base string) (llms.Model, error) {
			return openai.New(openai.WithToken(key), openai.WithModel("gpt-4o"), openai.WithEmbeddingModel("unused"),
				openai.WithBaseURL(base), openai.WithAPIType(openai.APITypeAzure), openai.WithAPIVersion("2024-10-21"))
		},
		"anthropic": func(base string) (llms.Model, error) {
			return anthropic.New(anthropic.WithToken(key), anthropic.WithModel("claude-sonnet-5-6"), anthropic.WithBaseURL(base))
		},
		"googleai": func(base string) (llms.Model, error) {
			return googleai.New(context.Background(), googleai.WithAPIKey(key), googleai.WithDefaultModel("gemini-3.5-flash"),
				googleai.WithEndpoint(base))
		},
		"ollama": func(base string) (llms.Model, error) {
			return ollama.New(ollama.WithAPIKey(key), ollama.WithModel("qwen3.5:4b"), ollama.WithServerURL(base))
		},
		"mistral": func(base string) (llms.Model, error) {
			return mistral.New(mistral.WithAPIKey(key), mistral.WithModel("mistral-large-latest"), mistral.WithEndpoint(base),
				mistral.WithMaxRetries(1))
		},
		"huggingface": func(base string) (llms.Model, error) {
			return huggingface.New(huggingface.WithToken(key), huggingface.WithModel("unit/test"), huggingface.WithURL(base))
		},
	}
	for door, open := range doors {
		for _, status := range []int{http.StatusFound, http.StatusTemporaryRedirect} {
			for where, host := range map[string]string{"its own host": "127.0.0.1", "another host": "localhost"} {
				t.Run(fmt.Sprintf("%s, %d to %s", door, status, where), func(t *testing.T) {
					t.Parallel()

					var mu sync.Mutex
					var withKey, without int
					server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
						if !strings.HasPrefix(r.URL.Path, "/moved") {
							_, port, _ := net.SplitHostPort(r.Host)
							http.Redirect(w, r, "http://"+net.JoinHostPort(host, port)+"/moved", status) //nolint:gosec // the redirect is the test
							return
						}
						mu.Lock()
						defer mu.Unlock()
						if strings.Contains(fmt.Sprint(r.Header, r.URL.RawQuery), key) {
							withKey++
						} else {
							without++
						}
						w.WriteHeader(http.StatusBadRequest)
					}))
					defer server.Close()

					model, err := open(server.URL)
					require.NoError(t, err)
					_, err = model.GenerateContent(context.Background(), []llms.MessageContent{
						llms.TextParts(llms.ChatMessageTypeHuman, "hi"),
					})
					require.Error(t, err)

					mu.Lock()
					defer mu.Unlock()
					require.Positive(t, withKey+without, "the redirect was not followed")
					if host == "localhost" {
						assert.Zero(t, withKey, "the key went to another host")
					} else {
						assert.Zero(t, without, "the key was lost on its own host")
					}
				})
			}
		}
	}
}
