package googleai

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCreateEmbedding_EmptyInput(t *testing.T) {
	t.Parallel()

	g := &GoogleAI{}

	result, err := g.CreateEmbedding(context.Background(), []string{})

	assert.NoError(t, err)
	assert.NotNil(t, result)
	assert.Len(t, result, 0)
}

func TestEmbeddingsAreAskedByTheHundredAndKeepTheirOrder(t *testing.T) {
	t.Parallel()

	var batches []int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var asked struct {
			Requests []struct {
				Content struct {
					Parts []struct {
						Text json.Number `json:"text"`
					} `json:"parts"`
				} `json:"content"`
			} `json:"requests"`
		}
		if err := json.NewDecoder(r.Body).Decode(&asked); err != nil {
			t.Errorf("decode the request: %v", err)
			return
		}
		batches = append(batches, len(asked.Requests))
		embeddings := make([]map[string]any, 0, len(asked.Requests))
		for _, request := range asked.Requests {
			embeddings = append(embeddings, map[string]any{"values": []json.Number{request.Content.Parts[0].Text}})
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"embeddings": embeddings})
	}))
	defer srv.Close()
	llm, err := New(context.Background(), WithAPIKey("k"), WithDefaultEmbeddingModel("gemini-embedding-001"),
		WithHTTPClient(&http.Client{Transport: &toLocalServer{host: srv.Listener.Addr().String()}}))
	require.NoError(t, err)

	texts := make([]string, 250)
	for i := range texts {
		texts[i] = fmt.Sprint(i)
	}
	got, err := llm.CreateEmbedding(context.Background(), texts)

	require.NoError(t, err)
	assert.Equal(t, []int{100, 100, 50}, batches)
	require.Len(t, got, len(texts))
	for i, vector := range got {
		require.Equal(t, []float32{float32(i)}, vector)
	}

	stopped, stop := context.WithCancel(context.Background())
	stop()
	_, err = llm.CreateEmbedding(stopped, texts)
	require.ErrorIs(t, err, context.Canceled)
	assert.Len(t, batches, 3)
}
