package googleai

import (
	"net/http"
	"os"
	"reflect"

	"github.com/vxcontrol/langchaingo/llms"

	"google.golang.org/api/option"
	"google.golang.org/grpc"
)

// Options is a set of options for GoogleAI and Vertex clients.
type Options struct {
	CloudProject          string
	CloudLocation         string
	DefaultModel          string
	DefaultEmbeddingModel string
	DefaultCandidateCount int
	DefaultMaxTokens      int
	DefaultTemperature    float64
	DefaultTopK           int
	DefaultTopP           float64
	HarmThreshold         HarmBlockThreshold
	APIKey                string
	HTTPClient            *http.Client

	ClientOptions []option.ClientOption

	BaseURL string

	credentialsFile       string
	credentialsJSON       []byte
	apiKeyFromEnvironment bool

	unhonoredOnREST []string

	// ownClientOptions counts what the With* options appended; New refuses any
	// ClientOptions beyond it, because the GenAI SDK cannot carry them.
	ownClientOptions int

	// Set by the WithDefault* sampling options, so a configured zero still reaches
	// the wire.
	temperatureFromCaller bool
	topKFromCaller        bool
	topPFromCaller        bool

	noModelLookup bool
}

func DefaultOptions() Options {
	return Options{
		CloudProject:          "",
		CloudLocation:         "",
		DefaultModel:          "gemini-2.5-flash",
		DefaultEmbeddingModel: "gemini-embedding-001",
		DefaultCandidateCount: 1,
		DefaultMaxTokens:      llms.DefaultMaxTokens,
		HarmThreshold:         HarmBlockNone,
	}
}

// EnsureAuthPresent attempts to ensure that the client has authentication information. If it does not, it will attempt to use the GOOGLE_API_KEY environment variable.
func (o *Options) EnsureAuthPresent() {
	if o.APIKey == "" && !hasAuthOptions(o.ClientOptions) {
		if key := os.Getenv("GOOGLE_API_KEY"); key != "" {
			WithAPIKey(key)(o)
			o.apiKeyFromEnvironment = true
		}
	}
}

type Option func(*Options)

// WithAPIKey passes the API KEY (token) to the client. This is useful for
// googleai clients.
func WithAPIKey(apiKey string) Option {
	return func(opts *Options) {
		opts.APIKey = apiKey
		opts.ClientOptions = append(opts.ClientOptions, option.WithAPIKey(apiKey))
		opts.ownClientOptions++
	}
}

// WithCredentialsJSON append a ClientOption that authenticates
// API calls with the given service account or refresh token JSON
// credentials.
func WithCredentialsJSON(credentialsJSON []byte) Option {
	return func(opts *Options) {
		if len(credentialsJSON) == 0 {
			return
		}
		opts.credentialsJSON = credentialsJSON
		opts.ClientOptions = append(opts.ClientOptions, option.WithCredentialsJSON(credentialsJSON))
		opts.ownClientOptions++
	}
}

// WithCredentialsFile append a ClientOption that authenticates
// API calls with the given service account or refresh token JSON
// credentials file.
func WithCredentialsFile(credentialsFile string) Option {
	return func(opts *Options) {
		if credentialsFile == "" {
			return
		}
		opts.credentialsFile = credentialsFile
		opts.ClientOptions = append(opts.ClientOptions, option.WithCredentialsFile(credentialsFile))
		opts.ownClientOptions++
	}
}

// WithRest is accepted for compatibility and does nothing: the Google GenAI SDK
// speaks REST on every backend, so there is no transport left to switch.
func WithRest() Option {
	return func(*Options) {}
}

// WithGRPCClient is accepted for compatibility: the Google GenAI SDK speaks REST
// only, so New refuses it with ErrOptionNotHonored.
func WithGRPCClient(grpcClient *grpc.ClientConn) Option {
	return func(opts *Options) {
		opts.unhonoredOnREST = append(opts.unhonoredOnREST, "WithGRPCClient")
		opts.ClientOptions = append(opts.ClientOptions, option.WithGRPCConn(grpcClient))
		opts.ownClientOptions++
	}
}

// WithEndpoint sends the requests of both backends to endpoint.
func WithEndpoint(endpoint string) Option {
	return func(opts *Options) {
		opts.BaseURL = endpoint
	}
}

// WithHTTPClient makes the client send every request through httpClient. As
// with option.WithHTTPClient, it takes precedence over the credential options
// and application default credentials: on the Vertex backend the client must
// authenticate its own requests. Give it httputil.CheckRedirect: net/http alone
// carries the API key to whatever host a redirect names.
func WithHTTPClient(httpClient *http.Client) Option {
	return func(opts *Options) {
		opts.HTTPClient = httpClient
		opts.ClientOptions = append(opts.ClientOptions, option.WithHTTPClient(httpClient))
		opts.ownClientOptions++
	}
}

// WithGRPCConn is accepted for compatibility: the Google GenAI SDK speaks REST
// only, so New refuses it with ErrOptionNotHonored.
func WithGRPCConn(conn *grpc.ClientConn) Option {
	return func(opts *Options) {
		opts.unhonoredOnREST = append(opts.unhonoredOnREST, "WithGRPCConn")
		opts.ClientOptions = append(opts.ClientOptions, option.WithGRPCConn(conn))
		opts.ownClientOptions++
	}
}

// WithCloudProject passes the GCP cloud project name to the client. This is
// useful for vertex clients.
func WithCloudProject(p string) Option {
	return func(opts *Options) {
		opts.CloudProject = p
	}
}

// WithCloudLocation passes the GCP cloud location (region) name to the client.
// This is useful for vertex clients.
func WithCloudLocation(l string) Option {
	return func(opts *Options) {
		opts.CloudLocation = l
	}
}

// WithDefaultModel passes a default content model name to the client. This
// model name is used if not explicitly provided in specific client invocations.
func WithDefaultModel(defaultModel string) Option {
	return func(opts *Options) {
		opts.DefaultModel = defaultModel
	}
}

// WithDefaultModel passes a default embedding model name to the client. This
// model name is used if not explicitly provided in specific client invocations.
func WithDefaultEmbeddingModel(defaultEmbeddingModel string) Option {
	return func(opts *Options) {
		opts.DefaultEmbeddingModel = defaultEmbeddingModel
	}
}

// WithDefaultCandidateCount sets the candidate count for the model.
func WithDefaultCandidateCount(defaultCandidateCount int) Option {
	return func(opts *Options) {
		opts.DefaultCandidateCount = defaultCandidateCount
	}
}

// WithDefaultMaxTokens sets the maximum token count for the model.
func WithDefaultMaxTokens(maxTokens int) Option {
	return func(opts *Options) {
		opts.DefaultMaxTokens = maxTokens
	}
}

// WithDefaultTemperature sets the sampling temperature used when a call does not
// set one of its own.
func WithDefaultTemperature(defaultTemperature float64) Option {
	return func(opts *Options) {
		opts.DefaultTemperature = defaultTemperature
		opts.temperatureFromCaller = true
	}
}

// WithDefaultTopK sets the TopK for the model.
func WithDefaultTopK(defaultTopK int) Option {
	return func(opts *Options) {
		opts.DefaultTopK = defaultTopK
		opts.topKFromCaller = true
	}
}

// WithDefaultTopP sets the TopP for the model.
func WithDefaultTopP(defaultTopP float64) Option {
	return func(opts *Options) {
		opts.DefaultTopP = defaultTopP
		opts.topPFromCaller = true
	}
}

// WithHarmThreshold sets the safety/harm setting for the model, potentially
// limiting any harmful content it may generate.
func WithHarmThreshold(ht HarmBlockThreshold) Option {
	return func(opts *Options) {
		opts.HarmThreshold = ht
	}
}

// WithCachedContent enables the use of pre-created cached content.
// The cached content must be created separately using Client.CreateCachedContent.
// This is different from Anthropic's inline cache control.
func WithCachedContent(name string) llms.CallOption {
	return func(o *llms.CallOptions) {
		if o.Metadata == nil {
			o.Metadata = make(map[string]any)
		}
		o.Metadata["googleai:cached_content"] = name
	}
}

type HarmBlockThreshold string

const (
	// HarmBlockUnspecified means threshold is unspecified.
	HarmBlockUnspecified HarmBlockThreshold = "HARM_BLOCK_THRESHOLD_UNSPECIFIED"
	// HarmBlockLowAndAbove means content with NEGLIGIBLE will be allowed.
	HarmBlockLowAndAbove HarmBlockThreshold = "BLOCK_LOW_AND_ABOVE"
	// HarmBlockMediumAndAbove means content with NEGLIGIBLE and LOW will be allowed.
	HarmBlockMediumAndAbove HarmBlockThreshold = "BLOCK_MEDIUM_AND_ABOVE"
	// HarmBlockOnlyHigh means content with NEGLIGIBLE, LOW, and MEDIUM will be allowed.
	HarmBlockOnlyHigh HarmBlockThreshold = "BLOCK_ONLY_HIGH"
	// HarmBlockNone means all content will be allowed.
	HarmBlockNone HarmBlockThreshold = "BLOCK_NONE"
)

// defaultTemperature reports the temperature to send when a call sets none; false
// leaves the model's own default in force.
func (o Options) defaultTemperature() (float64, bool) {
	return o.DefaultTemperature, o.temperatureFromCaller || o.DefaultTemperature != 0
}

// helper to inspect incoming client options for auth options.
func hasAuthOptions(opts []option.ClientOption) bool {
	for _, opt := range opts {
		v := reflect.ValueOf(opt)
		ts := v.Type().String()

		switch ts {
		case "option.withAPIKey":
			return v.String() != ""

		case "option.withTokenSource",
			"option.withCredentialsFile",
			"option.withCredentialsJSON":
			return true
		}
	}
	return false
}

// WithoutModelLookup keeps the client from asking the Gemini API what a model the
// tables do not list supports; such a model then follows the tables alone.
func WithoutModelLookup() Option {
	return func(o *Options) {
		o.noModelLookup = true
	}
}
