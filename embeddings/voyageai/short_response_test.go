package voyageai

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/vxcontrol/langchaingo/embeddings"

	"github.com/stretchr/testify/require"
)

func embedderAnswering(t *testing.T, body string) *VoyageAI {
	t.Helper()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(srv.Close)

	v, err := NewVoyageAI(WithToken("t"), WithBaseURL(srv.URL))
	require.NoError(t, err)

	return v
}

func TestEmbedQueryRefusesAnAnswerWithoutVectors(t *testing.T) {
	t.Parallel()

	v := embedderAnswering(t, `{"data":[]}`)

	emb, err := v.EmbedQuery(t.Context(), "hi")
	require.ErrorIs(t, err, embeddings.ErrNoEmbedding)
	require.Nil(t, emb)
}

func TestEmbedDocumentsRefusesAShortAnswer(t *testing.T) {
	t.Parallel()

	v := embedderAnswering(t, `{"data":[{"embedding":[0.1]}]}`)

	emb, err := v.EmbedDocuments(t.Context(), []string{"one", "two"})
	require.ErrorIs(t, err, embeddings.ErrShortEmbedding)
	require.Nil(t, emb)
}

func TestEmbedDocumentsKeepsAFullAnswer(t *testing.T) {
	t.Parallel()

	v := embedderAnswering(t, `{"data":[{"embedding":[0.1]},{"embedding":[0.2]}]}`)

	emb, err := v.EmbedDocuments(t.Context(), []string{"one", "two"})
	require.NoError(t, err)
	require.Len(t, emb, 2)
}

func TestAQueryLosesItsNewLinesLikeADocument(t *testing.T) {
	t.Parallel()

	var inputs []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Input json.RawMessage `json:"input"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		inputs = append(inputs, string(req.Input))
		_, _ = w.Write([]byte(`{"data":[{"embedding":[1]}]}`))
	}))
	t.Cleanup(srv.Close)

	for _, strip := range []bool{true, false} {
		v, err := NewVoyageAI(WithToken("token"), WithBaseURL(srv.URL), WithStripNewLines(strip))
		require.NoError(t, err)
		_, err = v.EmbedQuery(t.Context(), "open\nports")
		require.NoError(t, err)
		_, err = v.EmbedDocuments(t.Context(), []string{"open\nports"})
		require.NoError(t, err)
	}

	require.Equal(t, []string{`"open ports"`, `["open ports"]`, `"open\nports"`, `["open\nports"]`}, inputs)
}

func TestAFailedRequestKeepsTheSecretsOfItsAddress(t *testing.T) {
	t.Parallel()

	for _, address := range []string{"http://user:pass@127.0.0.1:1/?token=secret", "http://user:secret%Pass@host"} {
		v, err := NewVoyageAI(WithToken("t"), WithBaseURL(address))
		require.NoError(t, err)
		_, err = v.EmbedQuery(t.Context(), "hi")
		require.Error(t, err)
		require.NotContains(t, err.Error(), "secret")
	}
}
