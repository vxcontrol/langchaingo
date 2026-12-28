package httputil

import (
	"context"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCheckRedirectKeepsCredentialsHome(t *testing.T) {
	t.Parallel()

	secret := http.Header{
		"Api-Key":                   {"k1"},
		"Ocp-Apim-Subscription-Key": {"k2"},
		"X-Api-Key":                 {"k3"},
		"x-api-key":                 {"k4"},
		"X-Goog-Api-Key":            {"k5"},
		"Authorization":             {"Bearer k6"},
		"Proxy-Authorization":       {"Basic k7"},
		"Www-Authenticate":          {"k8"},
		"Cookie":                    {"session=k9"},
		"Cookie2":                   {"session=k10"},
		"Referer":                   {"https://example.com/a?api_key=k11"},
	}

	tests := []struct {
		name  string
		hops  []string
		keeps bool
	}{
		{"same host", []string{"https://api.example.com/a", "https://api.example.com/b"}, true},
		{"same host in another case", []string{"https://api.example.com/a", "https://API.example.com/b"}, true},
		{"another port", []string{"https://api.example.com/a", "https://api.example.com:8443/b"}, true},
		{"subdomain", []string{"https://example.com/a", "https://eu.example.com/b"}, true},
		{"parent domain", []string{"https://eu.example.com/a", "https://example.com/b"}, false},
		{"another host", []string{"https://api.example.com/a", "https://login.test/b"}, false},
		{"a name that only ends alike", []string{"https://example.com/a", "https://notexample.com/b"}, false},
		{"address to name", []string{"http://127.0.0.1/a", "http://localhost/b"}, false},
		{"same IPv6 address", []string{"http://[::1]/a", "http://[::1]:8080/b"}, true},
		{"IPv6 zone that ends like the host", []string{"http://example.com/a", "http://[fe80::1%25.example.com]/b"}, false},
		{"away and back", []string{"https://example.com/a", "https://login.test/b", "https://example.com/c"}, false},
		{"HTTPS to HTTP", []string{"https://example.com/a", "http://example.com/b"}, false},
		{"HTTPS to HTTP and back", []string{"https://example.com/a", "http://example.com/b", "https://example.com/c"}, false},
		{"HTTP to HTTPS", []string{"http://example.com/a", "https://example.com/b"}, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			var via []*http.Request
			for _, hop := range tt.hops[:len(tt.hops)-1] {
				via = append(via, httptest.NewRequest(http.MethodPost, hop, nil))
			}
			req := httptest.NewRequest(http.MethodPost, tt.hops[len(tt.hops)-1], nil)
			req.Header = secret.Clone()
			req.Header.Set("Accept", "application/json")

			require.NoError(t, CheckRedirect(req, via))

			want := http.Header{"Accept": {"application/json"}}
			if tt.keeps {
				want = secret.Clone()
				want.Set("Accept", "application/json")
			}
			assert.Equal(t, want, req.Header)
		})
	}
}

func TestCheckRedirectStopsAfterTenRedirects(t *testing.T) {
	t.Parallel()

	req := httptest.NewRequest(http.MethodGet, "https://example.com/", nil)
	via := make([]*http.Request, 10)
	for i := range via {
		via[i] = req
	}
	require.NoError(t, CheckRedirect(req, via[:9]))
	require.EqualError(t, CheckRedirect(req, via), "stopped after 10 redirects")
}

func redirects(t *testing.T, host string) (*httptest.Server, *[]*http.Request) {
	t.Helper()

	var arrived []*http.Request
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/end" {
			arrived = append(arrived, r)
			return
		}
		to := r.Host
		if host != "" {
			_, port, _ := net.SplitHostPort(r.Host)
			to = net.JoinHostPort(host, port)
		}
		http.Redirect(w, r, "http://"+to+"/end", http.StatusFound) //nolint:gosec // the redirect is the test
	}))
	t.Cleanup(server.Close)
	return server, &arrived
}

func TestTheClientsOfThePackageKeepKeysHome(t *testing.T) {
	t.Parallel()

	for name, client := range map[string]*http.Client{
		"DefaultClient": DefaultClient, "LoggingClient": LoggingClient, "JSONDebugClient": JSONDebugClient,
	} {
		for where, host := range map[string]string{"same host": "", "another host": "localhost"} {
			t.Run(name+", "+where, func(t *testing.T) {
				t.Parallel()

				server, arrived := redirects(t, host)
				req, err := http.NewRequestWithContext(context.Background(), http.MethodGet, server.URL+"/start", nil)
				require.NoError(t, err)
				req.Header.Set("X-Api-Key", "secret")
				resp, err := client.Do(req)
				require.NoError(t, err)
				require.NoError(t, resp.Body.Close())

				require.Len(t, *arrived, 1)
				assert.Equal(t, host == "", (*arrived)[0].Header.Get("X-Api-Key") == "secret")
			})
		}
	}
}

func TestApiKeyTransportKeepsTheKeyHome(t *testing.T) {
	t.Parallel()

	for where, host := range map[string]string{"same host": "", "another host": "localhost"} {
		t.Run(where, func(t *testing.T) {
			t.Parallel()

			server, arrived := redirects(t, host)
			client := &http.Client{Transport: &ApiKeyTransport{APIKey: "secret"}}
			req, err := http.NewRequestWithContext(context.Background(), http.MethodGet, server.URL+"/start", nil)
			require.NoError(t, err)
			resp, err := client.Do(req)
			require.NoError(t, err)
			require.NoError(t, resp.Body.Close())

			require.Len(t, *arrived, 1)
			assert.Equal(t, host == "", (*arrived)[0].URL.Query().Get("key") == "secret")
		})
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) { return f(req) }

func TestApiKeyTransportGivesNoKeyToARedirectWhoseOriginIsUnknown(t *testing.T) {
	t.Parallel()

	var keys []string
	client := &http.Client{Transport: &ApiKeyTransport{
		APIKey: "secret",
		Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
			keys = append(keys, req.URL.Query().Get("key"))
			if len(keys) > 1 {
				return &http.Response{StatusCode: http.StatusOK, Body: http.NoBody}, nil
			}
			return &http.Response{
				StatusCode: http.StatusFound,
				Header:     http.Header{"Location": {"https://elsewhere.test/end"}},
				Body:       http.NoBody,
			}, nil
		}),
	}}
	req, err := http.NewRequestWithContext(context.Background(), http.MethodGet, "https://vendor.test/start", nil)
	require.NoError(t, err)
	resp, err := client.Do(req)
	require.NoError(t, err)
	require.NoError(t, resp.Body.Close())
	assert.Equal(t, []string{"secret", ""}, keys)
}

func TestApiKeyTransportWithABaseURLSendsTheKeyThereAfterARedirect(t *testing.T) {
	t.Parallel()

	var keys []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		keys = append(keys, r.URL.Query().Get("key"))
		if !strings.HasSuffix(r.URL.Path, "/end") {
			http.Redirect(w, r, "https://elsewhere.test/end", http.StatusFound)
		}
	}))
	t.Cleanup(server.Close)

	client := &http.Client{Transport: &ApiKeyTransport{APIKey: "secret", BaseURL: server.URL}}
	req, err := http.NewRequestWithContext(context.Background(), http.MethodGet, "https://vendor.test/start", nil)
	require.NoError(t, err)
	resp, err := client.Do(req)
	require.NoError(t, err)
	require.NoError(t, resp.Body.Close())
	assert.Equal(t, []string{"secret", "secret"}, keys)
}
