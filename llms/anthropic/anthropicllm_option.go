package anthropic

import (
	"github.com/vxcontrol/langchaingo/llms/anthropic/internal/anthropicclient"
)

const (
	tokenEnvVarName = "ANTHROPIC_API_KEY" //nolint:gosec
)

// MaxTokensAnthropicSonnet35 is the header value for specifying the maximum number of tokens
// when using the Anthropic Sonnet 3.5 model.
const MaxTokensAnthropicSonnet35 = "max-tokens-3-5-sonnet-2024-07-15" //nolint:gosec // This is not a sensitive value.

// FederationConfig names the federation rule a workload exchanges its identity
// token under, and where that token comes from.
type FederationConfig = anthropicclient.FederationConfig

// AssertionSource yields the identity token to exchange. It is called for every
// exchange, not once per client.
type AssertionSource = anthropicclient.AssertionSource

// AssertionFromFile reads the identity token from path on every exchange.
func AssertionFromFile(path string) AssertionSource {
	return anthropicclient.AssertionFromFile(path)
}

// AssertionFromString yields a fixed identity token.
func AssertionFromString(assertion string) AssertionSource {
	return anthropicclient.AssertionFromString(assertion)
}

type options struct {
	token      string
	federation *FederationConfig
	model      string
	baseURL    string
	httpClient anthropicclient.Doer

	useLegacyTextCompletionsAPI bool

	// If supplied, the 'anthropic-beta' header will be added to the request with the given value.
	anthropicBetaHeader string

	// Default cache strategy to apply to all requests unless overridden at call-time.
	defaultCacheStrategy *CacheStrategy

	noModelLookup bool
}

type Option func(*options)

// WithToken passes the Anthropic API token to the client. If not set, the token
// is read from the ANTHROPIC_API_KEY environment variable.
func WithToken(token string) Option {
	return func(opts *options) {
		opts.token = token
	}
}

// WithFederation authenticates with short-lived tokens exchanged from the
// workload's identity provider, instead of a static API key. It replaces
// WithToken and the ANTHROPIC_API_KEY environment variable.
func WithFederation(cfg FederationConfig) Option {
	return func(opts *options) {
		opts.federation = &cfg
	}
}

// WithModel passes the Anthropic model to the client.
func WithModel(model string) Option {
	return func(opts *options) {
		opts.model = model
	}
}

// WithBaseURL passes the Anthropic base URL to the client, with the version in it, unlike
// the ANTHROPIC_BASE_URL of Anthropic's own SDKs: https://gateway.example.com/v1.
// If not set, the default base URL is used.
func WithBaseURL(baseURL string) Option {
	return func(opts *options) {
		opts.baseURL = baseURL
	}
}

// WithHTTPClient allows setting a custom HTTP client. If not set, the default value
// is httputil.DefaultClient. Give a client of your own httputil.CheckRedirect: net/http
// alone carries the API key to whatever host a redirect names.
func WithHTTPClient(client anthropicclient.Doer) Option {
	return func(opts *options) {
		opts.httpClient = client
	}
}

// WithLegacyTextCompletionsAPI enables the use of the legacy text completions API.
func WithLegacyTextCompletionsAPI() Option {
	return func(opts *options) {
		opts.useLegacyTextCompletionsAPI = true
	}
}

// WithAnthropicBetaHeader adds the Anthropic Beta header to support extended options.
func WithAnthropicBetaHeader(value string) Option {
	return func(opts *options) {
		opts.anthropicBetaHeader = value
	}
}

// WithDefaultCacheStrategy sets the default caching strategy for all requests made by this client.
// This strategy will be applied to all GenerateContent/Call invocations unless overridden
// by a call-level WithCacheStrategy option.
//
// This is safe and cost-effective when:
// - You have stable tools that don't change (CacheTools: true saves 90% on tools from 2nd request)
// - You use the same system prompt across conversations (CacheSystem: true)
// - You want automatic conversation history caching (CacheMessages: true for multi-turn)
//
// Example for AI agent with stable tools:
//
//	llm, err := anthropic.New(
//	    anthropic.WithDefaultCacheStrategy(anthropic.CacheStrategy{
//	        CacheTools: true,  // Tools cached once, reused forever
//	        CacheSystem: true, // System prompt cached once
//	    }),
//	)
//
// A call-level WithCacheStrategy replaces it for that call.
func WithDefaultCacheStrategy(strategy CacheStrategy) Option {
	return func(opts *options) {
		opts.defaultCacheStrategy = &strategy
	}
}

// WithoutModelLookup keeps the door from asking the API what a model the tables
// do not list supports; such a model then follows the tables alone.
func WithoutModelLookup() Option {
	return func(opts *options) {
		opts.noModelLookup = true
	}
}
