package mistral

import (
	"cmp"
	"net/http"
	"net/http/httptest"
	stdhttputil "net/http/httputil"
	"net/url"
	"os"
	"regexp"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/httputil"
	"github.com/vxcontrol/langchaingo/internal/httprr"
	"github.com/vxcontrol/langchaingo/testing/llmtest"
)

var randomSeed = regexp.MustCompile(`"random_seed":\d+`)

func withoutTheSDKsSeed(req *http.Request) error {
	body, ok := req.Body.(*httprr.Body)
	if !ok {
		return nil
	}
	body.Data = randomSeed.ReplaceAll(body.Data, []byte(`"random_seed":0`))
	req.ContentLength = int64(len(body.Data))
	return nil
}

func TestLLM(t *testing.T) {
	httprr.SkipIfRecordingMissing(t)
	transport := httputil.DefaultTransport
	if base := os.Getenv("MISTRAL_BASE_URL"); base != "" {
		transport = &httputil.ApiKeyTransport{Transport: transport, BaseURL: base}
	}
	rr := httprr.OpenForTest(t, transport)
	rr.ScrubReq(withoutTheSDKsSeed)
	token := "test-api-key"
	if rr.Recording() {
		token = cmp.Or(os.Getenv("MISTRAL_API_KEY"), token)
	}

	vendor, err := url.Parse("https://api.mistral.ai")
	require.NoError(t, err)
	recorded := httptest.NewServer(&stdhttputil.ReverseProxy{Transport: rr, Rewrite: func(r *stdhttputil.ProxyRequest) {
		r.SetURL(vendor)
		r.Out.Header.Del("Accept-Encoding")
	}})
	t.Cleanup(recorded.Close)

	llm, err := New(WithAPIKey(token), WithEndpoint(recorded.URL), WithModel("mistral-small-latest"))
	require.NoError(t, err)

	llmtest.TestLLM(t, llm)
}
