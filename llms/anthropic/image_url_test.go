package anthropic_test

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/anthropic"
)

func sendImage(t *testing.T, image llms.ContentPart) (json.RawMessage, int32, error) {
	t.Helper()

	var body []byte
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		body, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"msg_test","type":"message","role":"assistant",`+
			`"model":"claude-sonnet-4-5","content":[{"type":"text","text":"a cat"}],`+
			`"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`)
	}))
	t.Cleanup(srv.Close)

	llm, err := anthropic.New(anthropic.WithToken("test-key"),
		anthropic.WithBaseURL(srv.URL), anthropic.WithModel("claude-sonnet-4-5"))
	require.NoError(t, err)

	_, err = llm.GenerateContent(context.Background(), []llms.MessageContent{{
		Role:  llms.ChatMessageTypeHuman,
		Parts: []llms.ContentPart{image, llms.TextContent{Text: "what is this?"}},
	}}, llms.WithMaxTokens(64))
	if err != nil {
		return nil, calls.Load(), err
	}

	var sent struct {
		Messages []struct {
			Content []json.RawMessage `json:"content"`
		} `json:"messages"`
	}
	require.NoError(t, json.Unmarshal(body, &sent))
	require.Len(t, sent.Messages, 1)
	require.Len(t, sent.Messages[0].Content, 2)
	return sent.Messages[0].Content[0], calls.Load(), nil
}

func TestAnImageURLGoesAsAURLSource(t *testing.T) {
	t.Parallel()

	image, _, err := sendImage(t, llms.ImageURLContent{URL: "https://example.com/cat.png"})

	require.NoError(t, err)
	assert.JSONEq(t, `{"type":"image","source":{"type":"url","url":"https://example.com/cat.png"}}`, string(image))
}

func TestADataURLImageGoesAsABase64Source(t *testing.T) {
	t.Parallel()

	image, _, err := sendImage(t, llms.ImageURLContent{URL: "data:image/png;base64,AQID"})

	require.NoError(t, err)
	assert.JSONEq(t, `{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AQID"}}`,
		string(image))
}

func TestABinaryImageGoesAsABase64Source(t *testing.T) {
	t.Parallel()

	image, _, err := sendImage(t, llms.BinaryPart("image/png", []byte{1, 2, 3}))

	require.NoError(t, err)
	assert.JSONEq(t, `{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AQID"}}`,
		string(image))
}

func TestAnImageURLOfAnotherSchemeIsRefusedBeforeTheRequest(t *testing.T) {
	t.Parallel()

	_, calls, err := sendImage(t, llms.ImageURLContent{URL: "file:///tmp/cat.png"})

	require.ErrorIs(t, err, anthropic.ErrUnsupportedContentType)
	assert.Zero(t, calls)
}

func TestAPictureThatEndsATurnCarriesTheCacheMarker(t *testing.T) {
	t.Parallel()

	for name, picture := range map[string]llms.ContentPart{
		"an address": llms.ImageURLContent{URL: "https://example.com/cat.png"},
		"a data URL": llms.ImageURLContent{URL: "data:image/png;base64,AQID"},
		"bytes":      llms.BinaryPart("image/png", []byte{1, 2, 3}),
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			doer := &messageDoer{answer: messageWith(`{"type":"text","text":"a cat"}`)}
			llm, err := anthropic.New(anthropic.WithToken("k"), anthropic.WithHTTPClient(doer), anthropic.WithModel("claude-sonnet-5"))
			require.NoError(t, err)
			_, err = llm.GenerateContent(t.Context(), []llms.MessageContent{{
				Role: llms.ChatMessageTypeHuman, Parts: []llms.ContentPart{llms.TextPart("what is this?"), picture},
			}}, anthropic.WithCacheStrategy(anthropic.CacheStrategy{CacheMessages: true}))
			require.NoError(t, err)

			var sent struct {
				Messages []struct {
					Content []struct {
						Type         string         `json:"type"`
						CacheControl map[string]any `json:"cache_control"`
					} `json:"content"`
				} `json:"messages"`
			}
			require.NoError(t, json.Unmarshal(doer.body, &sent))
			require.Len(t, sent.Messages[0].Content, 2)
			assert.Equal(t, "image", sent.Messages[0].Content[1].Type)
			assert.Equal(t, "ephemeral", sent.Messages[0].Content[1].CacheControl["type"])
		})
	}
}
