package httputil

import (
	"errors"
	"net/http"
	"net/url"
	"slices"
	"strings"
)

var credentialHeaders = []string{ //nolint:gochecknoglobals
	"Api-Key",
	"Ocp-Apim-Subscription-Key",
	"X-Api-Key",
	"X-Goog-Api-Key",
	"Authorization",
	"Proxy-Authorization",
	"Www-Authenticate",
	"Cookie",
	"Cookie2",
	"Referer",
}

const maxRedirects = 10

// CheckRedirect is a redirect policy for [http.Client] that keeps credentials
// where they were sent. A redirect to another host, or from HTTPS to HTTP, goes
// out without the headers that carry a key, a token or a cookie, and so does
// every request after it; the same host and its subdomains get them, the rule
// net/http has for Authorization. Like net/http, it stops after 10 redirects.
//
// [DefaultClient], [LoggingClient] and [JSONDebugClient] follow it. Give it to
// a client of your own that sends credentials: without it net/http hands
// headers such as X-Api-Key and Api-Key to whatever host a redirect names.
func CheckRedirect(req *http.Request, via []*http.Request) error {
	if len(via) >= maxRedirects {
		return errors.New("stopped after 10 redirects")
	}
	hops := make([]*url.URL, 0, len(via)+1)
	for _, r := range via {
		hops = append(hops, r.URL)
	}
	if !stayedHome(append(hops, req.URL)) {
		for name := range req.Header {
			if slices.Contains(credentialHeaders, http.CanonicalHeaderKey(name)) {
				delete(req.Header, name)
			}
		}
	}
	return nil
}

func redirectedAway(req *http.Request) bool {
	hops := []*url.URL{req.URL}
	for r := req; r.Response != nil; {
		if r = r.Response.Request; r == nil {
			return true
		}
		hops = append(hops, r.URL)
	}
	slices.Reverse(hops)
	return !stayedHome(hops)
}

func stayedHome(hops []*url.URL) bool {
	first := hops[0]
	return !slices.ContainsFunc(hops[1:], func(hop *url.URL) bool {
		downgraded := strings.EqualFold(first.Scheme, "https") && !strings.EqualFold(hop.Scheme, "https")
		return downgraded || !sameOrSubdomain(hop.Hostname(), first.Hostname())
	})
}

func sameOrSubdomain(host, parent string) bool {
	host, parent = strings.ToLower(host), strings.ToLower(parent)
	return host == parent || !strings.ContainsAny(host, ":%") && strings.HasSuffix(host, "."+parent)
}
