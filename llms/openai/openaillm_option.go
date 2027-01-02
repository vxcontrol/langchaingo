package openai

import (
	"github.com/vxcontrol/langchaingo/callbacks"
	"github.com/vxcontrol/langchaingo/llms/openai/internal/openaiclient"
)

const (
	tokenEnvVarName        = "OPENAI_API_KEY"      //nolint:gosec
	modelEnvVarName        = "OPENAI_MODEL"        //nolint:gosec
	baseURLEnvVarName      = "OPENAI_BASE_URL"     //nolint:gosec
	baseAPIBaseEnvVarName  = "OPENAI_API_BASE"     //nolint:gosec
	organizationEnvVarName = "OPENAI_ORGANIZATION" //nolint:gosec
)

type APIType openaiclient.APIType

const (
	APITypeOpenAI  APIType = APIType(openaiclient.APITypeOpenAI)
	APITypeAzure           = APIType(openaiclient.APITypeAzure)
	APITypeAzureAD         = APIType(openaiclient.APITypeAzureAD)
)

const (
	DefaultAPIVersion = "2023-05-15"
)

// Daybreak is the approval OpenAI gave an organization, not the program a request
// names: with the red one most models are still asked for daybreak_blue.
type Daybreak string

const (
	DaybreakBlue Daybreak = "blue"
	DaybreakRed  Daybreak = "red"
)

type options struct {
	token        string
	model        string
	baseURL      string
	organization string
	apiType      APIType
	daybreak     Daybreak
	httpClient   openaiclient.Doer

	responseFormat *ResponseFormat

	// fine tuning reasoning options for various LLM providers
	useReasoningMaxTokens bool
	modernReasoningFormat bool

	// preserve reasoning content in multi-turn conversations with tool calls
	preserveReasoningContent bool

	thinkingBlocks bool

	// carry a structured-output schema in the prompt for vendors without json_schema
	structuredOutputFallback bool

	noModelLookup bool

	// required when APIType is APITypeAzure or APITypeAzureAD
	apiVersion          string
	embeddingModel      string
	embeddingDimensions int

	callbackHandler callbacks.Handler
}

// Option is a functional option for the OpenAI client.
type Option func(*options)

// ResponseFormat is the response format for the OpenAI client.
type ResponseFormat = openaiclient.ResponseFormat

// ResponseFormatJSONSchema is the JSON Schema response format in structured output.
type ResponseFormatJSONSchema = openaiclient.ResponseFormatJSONSchema

// ResponseFormatJSONSchemaProperty is the JSON Schema property in structured output.
type ResponseFormatJSONSchemaProperty = openaiclient.ResponseFormatJSONSchemaProperty

// ResponseFormatJSON is the JSON response format.
var ResponseFormatJSON = &ResponseFormat{Type: "json_object"} //nolint:gochecknoglobals

// WithToken passes the OpenAI API token to the client. If not set, the token
// is read from the OPENAI_API_KEY environment variable. A token is required
// only for known public OpenAI-compatible providers; local backends such as
// vLLM may be used without one.
func WithToken(token string) Option {
	return func(opts *options) {
		opts.token = token
	}
}

// WithModel passes the OpenAI model to the client. If not set, the model
// is read from the OPENAI_MODEL environment variable.
// Required when ApiType is Azure.
func WithModel(model string) Option {
	return func(opts *options) {
		opts.model = model
	}
}

// WithEmbeddingModel passes the OpenAI model to the client. Required when ApiType is Azure.
func WithEmbeddingModel(embeddingModel string) Option {
	return func(opts *options) {
		opts.embeddingModel = embeddingModel
	}
}

// WithEmbeddingDimensions passes the OpenAI embeddings dimensions to the client.
// Requires a compatible model, test-embedding-3 or later.
// For more info, please check openai doc
// https://platform.openai.com/docs/api-reference/embeddings/create#embeddings-create-dimensions
func WithEmbeddingDimensions(dimensions int) Option {
	return func(opts *options) {
		opts.embeddingDimensions = dimensions
	}
}

// WithBaseURL passes the OpenAI base url to the client. If not set, the base url
// is read from the OPENAI_BASE_URL environment variable. If still not set in ENV
// VAR OPENAI_BASE_URL, then the default value is https://api.openai.com/v1 is used.
func WithBaseURL(baseURL string) Option {
	return func(opts *options) {
		opts.baseURL = baseURL
	}
}

// WithOrganization passes the OpenAI organization to the client. If not set, the
// organization is read from the OPENAI_ORGANIZATION.
func WithOrganization(organization string) Option {
	return func(opts *options) {
		opts.organization = organization
	}
}

// WithAPIType passes the api type to the client. If not set, the default value
// is APITypeOpenAI.
func WithAPIType(apiType APIType) Option {
	return func(opts *options) {
		opts.apiType = apiType
	}
}

// WithAPIVersion passes the api version to the client. If not set, the default value
// is DefaultAPIVersion.
func WithAPIVersion(apiVersion string) Option {
	return func(opts *options) {
		opts.apiVersion = apiVersion
	}
}

// WithHTTPClient allows setting a custom HTTP client. If not set, the default value
// is httputil.DefaultClient. Give a client of your own httputil.CheckRedirect: net/http
// alone carries an Azure key to whatever host a redirect names.
func WithHTTPClient(client openaiclient.Doer) Option {
	return func(opts *options) {
		opts.httpClient = client
	}
}

// WithCallback allows setting a custom Callback Handler.
func WithCallback(callbackHandler callbacks.Handler) Option {
	return func(opts *options) {
		opts.callbackHandler = callbackHandler
	}
}

// WithResponseFormat allows setting a custom response format.
func WithResponseFormat(responseFormat *ResponseFormat) Option {
	return func(opts *options) {
		opts.responseFormat = responseFormat
	}
}

// WithUsingReasoningMaxTokens allows to use reasoning max_tokens instead of effort.
// If reasoning max_tokens is set, it will be sent to the server instead of effort.
// Note: you must use this option within WithModernReasoningFormat(), otherwise it will be ignored.
func WithUsingReasoningMaxTokens() Option {
	return func(opts *options) {
		opts.useReasoningMaxTokens = true
	}
}

// WithModernReasoningFormat includes "reasoning" key and object value in the request payload.
// Otherways, it will be sent as a "reasoning_effort" string value.
func WithModernReasoningFormat() Option {
	return func(opts *options) {
		opts.modernReasoningFormat = true
	}
}

// WithPreserveReasoningContent sends each assistant turn's reasoning back as
// reasoning_content: on the turns that called a tool, and on every assistant
// turn for DeepSeek, Kimi, GLM and Qwen models. A model Mistral serves takes it on
// every turn as a thinking chunk at the head of content instead, and one that
// does not reason there takes none. A MiniMax M-series model named bare or under
// minimax/ takes it on every turn inside <think> tags at the head of content, on
// any host, unless the content already opens with a <think> block. A DeepSeek
// ("deepseek-") assistant turn that holds no reasoning goes back with an empty
// reasoning_content, which DeepSeek's thinking mode requires after the last user
// message; keep the reasoning DeepSeek returned in the history, since the empty
// field also stops DeepSeek from restoring it by the turn's tool call ID.
func WithPreserveReasoningContent() Option {
	return func(opts *options) {
		opts.preserveReasoningContent = true
	}
}

// WithThinkingBlocks keeps the signed thinking_blocks that a gateway outside the
// public providers, such as LiteLLM, returns for a Claude model, and sends them back
// on every assistant turn to such a gateway. Claude binds each block to everything
// sent before it, so use this only when the history going back is the history
// received: a block behind an edited prefix fails the request.
func WithThinkingBlocks() Option {
	return func(opts *options) {
		opts.thinkingBlocks = true
	}
}

// WithDaybreak asks OpenAI for the reduced refusals of its Daybreak program on
// every model the approval covers and sends such a call to the Responses API, where
// the fields only Chat Completions has are dropped with a warning. A call that API
// cannot carry, with stop words or with tools in the extra body, fares as without
// the option: it fails where the model refuses it, else it goes out with a warning
// that the program was not asked for. Any other model or host is called as without
// the option. An access_programs in the extra body replaces the option's.
func WithDaybreak(approval Daybreak) Option {
	return func(opts *options) {
		opts.daybreak = approval
	}
}

// WithStructuredOutputFallback lets a llms.WithStructuredOutput call reach a
// model whose vendor takes no json_schema response format: DeepSeek
// ("deepseek-" models), Z.ai GLM ("glm-" models, not the ones Mistral serves)
// and MiniMax-M4, which take json_object, and the other models of MiniMax's API,
// which take no response_format at all. The vendor's own host or a LiteLLM route
// prefix names it, and on any other private host the bare model name does; a
// public catalogue of many vendors keeps the native format. Instead of failing with
// [llms.ErrStructuredOutputUnsupported], the call appends the JSON Schema to the
// last user message (or adds a user message when there is none), sends
// response_format json_object where the vendor has it, and reports an
// [llms.WarningSubstitute]. The schema and its name are checked exactly as for
// the native path, so one schema serves both.
//
// Nothing on the server holds the answer to the schema, so it is validated
// locally: a single Markdown code fence around the whole answer and a thinking
// block at its head are removed first (streamed text chunks still carry them),
// and any other answer that is not exactly one JSON value matching the schema
// comes back together with [llms.ErrStructuredOutputValidation], which a caller
// should treat as retryable.
// A tool-call turn and a truncated answer are not validated; on these vendors
// max_tokens also covers the reasoning, so a tight budget can end on "length"
// with an empty answer (see [llms.WithFailOnTruncation]). Every other model keeps
// the native json_schema response format.
func WithStructuredOutputFallback() Option {
	return func(opts *options) {
		opts.structuredOutputFallback = true
	}
}

// WithoutModelLookup keeps the client from asking the vendor's own API (xAI,
// Moonshot, Mistral) what a model the tables do not list supports; such a model
// then follows the tables alone.
func WithoutModelLookup() Option {
	return func(opts *options) {
		opts.noModelLookup = true
	}
}
