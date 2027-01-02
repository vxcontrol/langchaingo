package ollama

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func recordingServer(t *testing.T, model string, answer func(body map[string]any) (int, string), opts ...Option) (*LLM, *[]map[string]any) {
	t.Helper()

	var bodies []map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body := map[string]any{"path": r.URL.Path}
		_ = json.NewDecoder(r.Body).Decode(&body)
		bodies = append(bodies, body)
		status, said := answer(body)
		w.WriteHeader(status)
		_, _ = io.WriteString(w, said+"\n")
	}))
	t.Cleanup(srv.Close)
	llm, err := New(append([]Option{WithServerURL(srv.URL), WithModel(model)}, opts...)...)
	require.NoError(t, err)
	return llm, &bodies
}

func TestAPromptOverTheWindowIsRefusedWhenTheCallerWantsNoCut(t *testing.T) {
	t.Parallel()

	const refusal = "request (9030 tokens) exceeds the available context size (2048 tokens), try increasing it"
	cutUnlessToldNotTo := func(body map[string]any) (int, string) {
		if body["truncate"] == false {
			return http.StatusBadRequest, `{"error":"` + refusal + `"}`
		}
		return http.StatusOK, `{"message":{"role":"assistant","content":"an answer to half of the prompt"},"done":true,"done_reason":"stop"}`
	}

	llm, _ := recordingServer(t, "llama3", cutUnlessToldNotTo, WithTruncate(false))
	_, err := llm.GenerateContent(t.Context(), human)
	var refused api.StatusError
	require.ErrorAs(t, err, &refused)
	assert.Equal(t, http.StatusBadRequest, refused.StatusCode)
	assert.ErrorContains(t, err, refusal)

	for model, opts := range map[string][]Option{
		"llama3":             nil,
		"gpt-oss:120b-cloud": {WithTruncate(false)},
	} {
		llm, bodies := recordingServer(t, model, cutUnlessToldNotTo, opts...)
		_, err = llm.GenerateContent(t.Context(), human)
		require.NoError(t, err)
		assert.NotContains(t, (*bodies)[0], "truncate", model)
	}
}

func TestTextsAreEmbeddedInOneRequestThatCutsALongOne(t *testing.T) {
	t.Parallel()

	llm, bodies := recordingServer(t, "nomic-embed-text", func(map[string]any) (int, string) {
		return http.StatusOK, `{"embeddings":[[1,0],[0,1],[0.5,0.5]]}`
	}, WithKeepAlive("5m"))
	vectors, err := llm.CreateEmbedding(t.Context(), []string{"one", "", "three"})
	require.NoError(t, err)
	assert.Equal(t, [][]float32{{1, 0}, {0, 1}, {0.5, 0.5}}, vectors)
	require.Len(t, *bodies, 1)
	sent := (*bodies)[0]
	assert.Equal(t, "/api/embed", sent["path"], "/api/embeddings refuses a text over the window of the model, and an empty one")
	assert.Equal(t, []any{"one", "", "three"}, sent["input"])
	assert.Equal(t, "5m0s", sent["keep_alive"])
	assert.NotEqual(t, false, sent["truncate"])

	vectors, err = llm.CreateEmbedding(t.Context(), nil)
	require.NoError(t, err)
	assert.Empty(t, vectors)
	assert.Len(t, *bodies, 1, "nothing to embed asks nothing")
}

func TestManyTextsGoInSeveralRequestsAndKeepTheirOrder(t *testing.T) {
	t.Parallel()

	llm, bodies := recordingServer(t, "nomic-embed-text", func(body map[string]any) (int, string) {
		vectors := []string{}
		for _, text := range body["input"].([]any) {
			vectors = append(vectors, "["+text.(string)+"]")
		}
		return http.StatusOK, `{"embeddings":[` + strings.Join(vectors, ",") + `]}`
	})
	texts, want := make([]string, 40), make([][]float32, 40)
	for i := range texts {
		texts[i], want[i] = strconv.Itoa(i), []float32{float32(i)}
	}
	vectors, err := llm.CreateEmbedding(t.Context(), texts)
	require.NoError(t, err)
	assert.Equal(t, want, vectors)
	require.Len(t, *bodies, 3)
	for i, size := range []int{16, 16, 8} {
		assert.Len(t, (*bodies)[i]["input"], size)
	}
}

func TestVectorsThatAreMissingAreAnError(t *testing.T) {
	t.Parallel()

	for said, want := range map[string]error{
		`{"embeddings":[[1,0]]}`:    ErrIncompleteEmbedding,
		`{"embeddings":[]}`:         ErrIncompleteEmbedding,
		`{"embeddings":[[1,0],[]]}`: ErrEmptyResponse,
	} {
		llm, _ := recordingServer(t, "nomic-embed-text", func(map[string]any) (int, string) { return http.StatusOK, said })
		_, err := llm.CreateEmbedding(t.Context(), []string{"one", "two"})
		assert.ErrorIs(t, err, want, said)
	}
	llm, _ := recordingServer(t, "llama3", func(map[string]any) (int, string) {
		return http.StatusNotImplemented, `{"error":"this model does not support embeddings"}`
	})
	_, err := llm.CreateEmbedding(t.Context(), []string{"one"})
	var refused api.StatusError
	require.ErrorAs(t, err, &refused)
	assert.Equal(t, http.StatusNotImplemented, refused.StatusCode)
}
