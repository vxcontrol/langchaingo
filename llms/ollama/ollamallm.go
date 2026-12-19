package ollama

import (
	"bufio"
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"net/http"
	"os"
	"reflect"
	"strconv"
	"strings"

	"github.com/vxcontrol/langchaingo/callbacks"
	"github.com/vxcontrol/langchaingo/internal/modelinfo"
	"github.com/vxcontrol/langchaingo/internal/streamend"
	"github.com/vxcontrol/langchaingo/internal/toolcall"
	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
	"github.com/vxcontrol/langchaingo/llms/streaming"
	"github.com/vxcontrol/langchaingo/llms/structuredoutput"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
)

const providerOllama = "ollama"

const (
	// CloudURL is the default Ollama Cloud API endpoint.
	// Use this URL when connecting to Ollama Cloud service with an API key.
	CloudURL = "https://ollama.com"
)

var (
	ErrEmptyResponse       = errors.New("no response")
	ErrIncompleteEmbedding = errors.New("not all input got embedded")
	ErrPullError           = errors.New("ollama model pull error")
	ErrPullTimeout         = errors.New("ollama model pull deadline exceeded")
)

// authRoundTripper is a proxy HTTP RoundTripper that adds Authorization header to requests.
// It wraps an existing RoundTripper and adds the API key as a Bearer token.
type authRoundTripper struct {
	apiKey    string
	transport http.RoundTripper
}

// RoundTrip implements the http.RoundTripper interface.
// It adds the Authorization header and delegates to the wrapped transport.
func (a *authRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	// Clone the request to avoid modifying the original
	clonedReq := req.Clone(req.Context())

	// Add Authorization header with Bearer token
	clonedReq.Header.Set("Authorization", "Bearer "+a.apiKey)

	// Use the wrapped transport to perform the actual request
	return a.transport.RoundTrip(clonedReq)
}

// LLM is a ollama LLM implementation.
type LLM struct {
	CallbacksHandler callbacks.Handler
	client           *api.Client
	options          options
	thinking         *modelinfo.Cache[modelThinking]
}

var _ llms.Model = (*LLM)(nil)

// New creates a new ollama LLM implementation.
func New(opts ...Option) (*LLM, error) {
	o := options{
		ollamaServerURL: envconfig.Host(),
		httpClient:      http.DefaultClient,
	}
	for _, opt := range opts {
		opt(&o)
	}

	// Check for API key in environment variable if not set explicitly
	if o.apiKey == "" {
		if envKey := os.Getenv("OLLAMA_API_KEY"); envKey != "" {
			o.apiKey = envKey
		}
	}

	// If API key is provided, wrap the HTTP client with auth transport
	httpClient := o.httpClient
	if o.apiKey != "" {
		// Get the underlying transport from the HTTP client
		transport := httpClient.Transport
		if transport == nil {
			transport = http.DefaultTransport
		}

		// Create a new HTTP client with the auth transport
		httpClient = &http.Client{
			Transport: &authRoundTripper{
				apiKey:    o.apiKey,
				transport: transport,
			},
			CheckRedirect: httpClient.CheckRedirect,
			Jar:           httpClient.Jar,
			Timeout:       httpClient.Timeout,
		}
	}

	client := api.NewClient(o.ollamaServerURL, httpClient)

	return &LLM{
		client:   client,
		options:  o,
		thinking: modelinfo.New[modelThinking](modelinfo.DefaultTTL),
	}, nil
}

// Call Implement the call interface for LLM.
func (o *LLM) Call(ctx context.Context, prompt string, options ...llms.CallOption) (string, error) {
	return llms.GenerateFromSinglePrompt(ctx, o, prompt, options...)
}

// GenerateContent implements the Model interface.
func (o *LLM) GenerateContent(ctx context.Context, messages []llms.MessageContent, options ...llms.CallOption) (response *llms.ContentResponse, err error) { // nolint: lll, cyclop, funlen, nonamedreturns
	// Emit exactly one closing callback: HandleLLMError on any error (config
	// preflight, transport or a structured-output validation failure), otherwise
	// HandleLLMGenerateContentEnd — consistent across every provider adapter. For a
	// structured-output validation failure response is non-nil (returned alongside
	// the typed error so usage is preserved); it is nil for a hard error.
	if o.CallbacksHandler != nil {
		o.CallbacksHandler.HandleLLMGenerateContentStart(ctx, messages)
		defer func() {
			if err != nil {
				o.CallbacksHandler.HandleLLMError(ctx, err)
			} else {
				o.CallbacksHandler.HandleLLMGenerateContentEnd(ctx, response)
			}
		}()
	}

	opts := llms.CallOptions{}
	for _, opt := range options {
		opt(&opts)
	}
	if numPredict := o.options.ollamaOptions.NumPredict; opts.MaxTokens == nil && numPredict > 0 {
		opts.MaxTokens = &numPredict
	}

	// override LLM model if set as llms.CallOption
	model := o.getModel(opts)
	if err := opts.ValidateReasoning(); err != nil {
		return nil, err
	}
	if err := llms.CheckToolCalls(messages); err != nil {
		return nil, err
	}
	warn := &llms.Warnings{}
	warn.AddInherited(model)
	toolsSent, err := warn.ToolsWithAFunction(model, opts.Tools)
	if err != nil {
		return nil, err
	}
	opts.Tools = toolsSent

	// convert messages to Ollama format
	chatMsgs, err := o.prepareMessages(messages)
	if err != nil {
		return nil, err
	}

	// pull model if enabled
	if o.options.pullModel {
		if err := o.pullModelIfNeeded(ctx, model); err != nil {
			return nil, fmt.Errorf("%w: %w", ErrPullError, err)
		}
	}

	req, err := o.createChatRequest(model, chatMsgs, opts)
	if err != nil {
		return nil, err
	}
	emulated := o.emulatesStructuredOutput(model, opts)
	if emulated {
		req.Messages = injectStructuredOutputPrompt(req.Messages, opts.StructuredOutput.Schema, len(opts.Tools) > 0)
	}

	reportOllamaOptions(warn, model, opts)
	req.Think = chooseThink(model, opts, o.thinkingFor(ctx, model, opts), warn)
	if o.servesCloud(model) {
		reportOllamaCloudFormat(warn, model, opts, o.options.format, emulated)
	}

	if err := o.processTools(req, opts.Tools); err != nil {
		return nil, err
	}

	resp, err := o.handleChat(ctx, req, opts)
	if err != nil {
		partial := o.createContentResponse(resp)
		if len(partial.Choices) == 0 || isEmptyChoice(partial.Choices[0]) {
			return nil, err
		}
		partial.Warnings = warn.List()
		return partial, err
	}

	response = o.createContentResponse(resp)
	response.Warnings = warn.List()
	if emulated {
		unwrapFencedAnswers(response)
	}

	if err = llms.CheckTruncation(response, opts); err != nil {
		return response, err
	}

	// When a schema was requested, validate the final response against it; the
	// response is returned alongside the typed error so usage is preserved. A
	// request without messages only loads the model and is left alone, as before.
	if len(req.Messages) > 0 {
		if err = o.validateStructuredOutput(opts, response); err != nil {
			return response, err
		}
	}

	return response, nil
}

// validateStructuredOutput validates each normal-final choice against the requested
// schema. Ollama marks a normal completion with done_reason "stop" (older servers
// may leave it empty); a truncated ("length") response is not final JSON.
func (o *LLM) validateStructuredOutput(opts llms.CallOptions, resp *llms.ContentResponse) error {
	so := opts.StructuredOutput
	if so == nil || resp == nil {
		return nil
	}
	model := o.getModel(opts)
	for i, choice := range resp.Choices {
		if choice.StopReason != "" && choice.StopReason != "stop" && !loadedOnly(choice.StopReason) {
			continue
		}
		// A tool-call turn is an intermediate step, not the final schema-typed
		// answer: its content is empty and must not be validated against the schema.
		if len(choice.ToolCalls) > 0 {
			continue
		}
		if err := structuredoutput.Validate(so.Schema, providerOllama, model, i, choice.StopReason, choice.Content); err != nil {
			return err
		}
	}
	return nil
}

// loadedOnly reports a done reason that says the server loaded or unloaded the
// model and generated nothing: no final answer, so a requested schema is not met.
func loadedOnly(doneReason string) bool {
	return doneReason == "load" || doneReason == "unload"
}

// unwrapFencedAnswers strips the Markdown code fence a model put around its whole
// answer despite the prompt instruction. It runs only for an emulated schema,
// where nothing on the server constrains the output.
func unwrapFencedAnswers(resp *llms.ContentResponse) {
	for _, choice := range resp.Choices {
		if len(choice.ToolCalls) == 0 && (choice.StopReason == "" || choice.StopReason == "stop") {
			choice.Content = structuredoutput.UnwrapFencedJSON(choice.Content)
		}
	}
}

// getModel determines which model to use based on options and defaults.
func (o *LLM) getModel(opts llms.CallOptions) string {
	if model := opts.GetModel(); model != "" {
		return model
	}
	return o.options.model
}

// prepareMessages converts LangChain message format to Ollama format.
func (o *LLM) prepareMessages(messages []llms.MessageContent) ([]api.Message, error) {
	chatMsgs := make([]api.Message, 0, len(messages))
	for _, mc := range messages {
		msgs, err := o.convertMessageContent(mc)
		if err != nil {
			return nil, err
		}
		chatMsgs = append(chatMsgs, msgs...)
	}
	return chatMsgs, nil
}

// convertMessageContent converts a single message content to Ollama format. Every
// tool result is a message of its own.
func (o *LLM) convertMessageContent(mc llms.MessageContent) ([]api.Message, error) {
	// Our input is a sequence of MessageContent, each of which potentially has
	// a sequence of Part that could be text, images etc.
	// We have to convert it to a format Ollama undestands: ChatRequest, which
	// has a sequence of Message, each of which has a role and content - single
	// text + potential images.
	msg := api.Message{Role: typeToRole(mc.Role)}

	// Look at all the parts in mc; expect to find a single Text part and
	// any number of binary parts.
	var text, thinking string
	var images []api.ImageData
	var toolCalls []api.ToolCall
	var results []api.Message

	for _, p := range mc.Parts {
		switch pt := p.(type) {
		case llms.TextContent:
			if text != "" && pt.Text != "" {
				text += "\n\nnext part of text\n\n"
			}
			text += pt.Text
			if thinking == "" && pt.Reasoning != nil {
				thinking = pt.Reasoning.Content
			}
		case llms.BinaryContent:
			images = append(images, pt.Data)
		case llms.ToolCall:
			tc, err := o.convertToolCall(pt)
			if err != nil {
				return nil, err
			}
			toolCalls = append(toolCalls, tc)
			if thinking == "" && pt.Reasoning != nil {
				thinking = pt.Reasoning.Content
			}
		case llms.ToolCallResponse:
			results = append(results, api.Message{Role: "tool", ToolName: pt.Name, Content: pt.Content})
		default:
			return nil, errors.New("only support Text and BinaryContent parts right now")
		}
	}

	if len(results) > 0 && text == "" && len(toolCalls) == 0 {
		results[len(results)-1].Images = images
		return results, nil
	}
	msg.Content = text
	msg.Images = images
	msg.ToolCalls = toolCalls
	if len(toolCalls) > 0 {
		msg.Thinking = thinking
	}
	return append([]api.Message{msg}, results...), nil
}

// convertToolCall converts LangChain tool call to Ollama format.
func (o *LLM) convertToolCall(toolCall llms.ToolCall) (api.ToolCall, error) {
	tc := api.ToolCall{
		Function: api.ToolCallFunction{
			Name:  toolCall.FunctionCall.Name,
			Index: parseToolCallID(toolCall.ID),
		},
	}

	fields, err := toolcall.DecodeFields(toolCall.FunctionCall.Arguments)
	if err != nil {
		return api.ToolCall{}, fmt.Errorf("error unmarshalling tool call arguments: %w", err)
	}
	tc.Function.Arguments = api.NewToolCallFunctionArguments()
	for _, field := range fields {
		tc.Function.Arguments.Set(field.Key, field.Value)
	}

	return tc, nil
}

func thinkByName(model string, opts llms.CallOptions) *api.ThinkValue {
	effort := opts.Reasoning.GetEffort(opts.GetMaxTokens())
	if takesOnlyGPTOSSLevels(model) {
		return &api.ThinkValue{Value: gptOSSLevel(effort)}
	}
	if knownLevel(string(effort)) {
		return &api.ThinkValue{Value: string(effort)}
	}
	return &api.ThinkValue{Value: true}
}

func knownLevel(effort string) bool {
	switch effort {
	case "low", "medium", "high", "max":
		return true
	}
	return false
}

func takesOnlyGPTOSSLevels(model string) bool {
	name := strings.ToLower(model)
	if idx := strings.LastIndex(name, "/"); idx != -1 {
		name = name[idx+1:]
	}
	return strings.HasPrefix(name, "gpt-oss")
}

func gptOSSLevel(effort llms.ReasoningEffort) string {
	switch effort {
	case llms.ReasoningMinimal, llms.ReasoningLow:
		return "low"
	case llms.ReasoningMedium:
		return "medium"
	default:
		return "high"
	}
}

// createChatRequest creates a chat request with the given parameters.
func (o *LLM) createChatRequest(model string, messages []api.Message, opts llms.CallOptions) (*api.ChatRequest, error) {
	format, err := o.resolveFormat(opts)
	if err != nil {
		return nil, err
	}

	// Get our ollamaOptions from llms.CallOptions
	ollamaOptions, err := makeOllamaOptionsFromOptions(o.options.ollamaOptions, opts)
	if err != nil {
		return nil, fmt.Errorf("error creating ollama options: %w", err)
	}

	stream := opts.StreamingFunc != nil

	req := &api.ChatRequest{
		Model:    model,
		Format:   format,
		Messages: messages,
		Options:  ollamaOptions,
		Stream:   &stream,
		Tools:    make(api.Tools, len(opts.Tools)),
	}

	keepAlive := o.options.keepAlive
	if keepAlive != nil {
		req.KeepAlive = &api.Duration{Duration: *keepAlive}
	}

	return req, nil
}

// resolveFormat picks the Ollama `format` field. A per-call structured-output
// schema is sent as the native JSON Schema (Ollama constrains generation to it);
// otherwise the legacy string mode is preserved unchanged — the client-level
// format, or "json" for JSONMode. Ollama Cloud always gets the empty format: it
// ignores the field, so a schema there is refused, unless
// WithCloudStructuredOutputFallback moves it into the prompt instead.
func (o *LLM) resolveFormat(opts llms.CallOptions) (json.RawMessage, error) {
	if so := opts.StructuredOutput; so != nil {
		if err := opts.ValidateStructuredOutput(); err != nil {
			return nil, err
		}
		if o.emulatesStructuredOutput(o.getModel(opts), opts) {
			return json.RawMessage(`""`), nil
		}
		if o.servesCloud(o.getModel(opts)) {
			return nil, &llms.ErrStructuredOutputUnsupported{
				Provider: providerOllama,
				Model:    o.getModel(opts),
				Reason:   ollamaCloudFormatReason,
			}
		}
		return so.Schema, nil
	}
	if o.servesCloud(o.getModel(opts)) {
		return json.RawMessage(`""`), nil
	}
	format := o.options.format
	if opts.JSONMode {
		format = "json"
	}
	return json.RawMessage(fmt.Sprintf(`"%s"`, format)), nil
}

const ollamaCloudFormatReason = "Ollama Cloud does not support structured outputs"

// emulatesStructuredOutput reports whether a structured-output call travels as a
// prompt instruction: the model runs on Ollama Cloud, which ignores the format
// field, and the client opted in with WithCloudStructuredOutputFallback.
func (o *LLM) emulatesStructuredOutput(model string, opts llms.CallOptions) bool {
	return opts.StructuredOutput != nil && o.options.cloudStructuredOutputFallback && o.servesCloud(model)
}

// injectStructuredOutputPrompt appends the schema instruction to the last user
// message. Ollama Cloud does not answer a conversation without a user turn, so
// when there is none the instruction becomes that turn.
func injectStructuredOutputPrompt(messages []api.Message, schema json.RawMessage, withTools bool) []api.Message {
	instruction := structuredoutput.PromptInstruction(schema, withTools)
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role == "user" {
			if messages[i].Content != "" {
				messages[i].Content += "\n\n"
			}
			messages[i].Content += instruction
			return messages
		}
	}
	return append(messages, api.Message{Role: "user", Content: instruction})
}

// servesCloud reports whether the model runs on Ollama Cloud: reached at
// ollama.com, or a cloud model a local server offloads, tagged "-cloud".
func (o *LLM) servesCloud(model string) bool {
	if _, tag, ok := strings.Cut(strings.ToLower(model), ":"); ok && (tag == "cloud" || strings.HasSuffix(tag, "-cloud")) {
		return true
	}
	if o.options.ollamaServerURL == nil {
		return false
	}
	host := strings.ToLower(o.options.ollamaServerURL.Hostname())
	return host == "ollama.com" || strings.HasSuffix(host, ".ollama.com")
}

// processTools adds tools to the chat request.
func (o *LLM) processTools(req *api.ChatRequest, tools []llms.Tool) error {
	for i := range tools {
		definition := tools[i]
		if definition.Function != nil {
			function := *definition.Function
			function.Parameters = toolcall.Schema(function.Parameters)
			definition.Function = &function
		}
		jt, err := json.Marshal(definition)
		if err != nil {
			return fmt.Errorf("error marshalling tool: %w", err)
		}

		var tool api.Tool
		err = json.Unmarshal(jt, &tool)
		if err != nil {
			return fmt.Errorf("error unmarshalling tool: %w", err)
		}

		req.Tools[i] = tool
	}

	return nil
}

func splitStreamed(splitter reasoning.ChunkContentSplitter, response api.ChatResponse) (text, thought string) {
	text, thought = splitter.Split(response.Message.Content)
	if response.Done {
		lastText, lastThought := splitter.Flush()
		text, thought = text+lastText, thought+lastThought
	}
	return text, thought + response.Message.Thinking
}

// handleChat sends the chat request and processes the streaming response.
func (o *LLM) handleChat(ctx context.Context, req *api.ChatRequest, opts llms.CallOptions) (api.ChatResponse, error) {
	defer streaming.CallWithDone(ctx, opts.StreamingFunc) //nolint:errcheck

	var (
		resp              api.ChatResponse
		streamedResponse  strings.Builder
		streamedThinking  strings.Builder
		streamedToolCalls []api.ToolCall
		finished          bool
	)

	splitter := reasoning.NewChunkContentSplitter()
	fn := func(response api.ChatResponse) error {
		textContent, reasoningContent := splitStreamed(splitter, response)
		if opts.StreamingFunc != nil {
			reasoning := &reasoning.ContentReasoning{Content: reasoningContent}
			if err := streaming.CallWithReasoning(ctx, opts.StreamingFunc, reasoning); err != nil {
				return fmt.Errorf("error calling streaming reasoning: %w", err)
			}
			if err := streaming.CallWithText(ctx, opts.StreamingFunc, textContent); err != nil {
				return fmt.Errorf("error calling streaming text: %w", err)
			}
		}

		for _, tc := range response.Message.ToolCalls {
			toolCallID := makeToolCallID(tc.Function.Index, tc.Function.Name)
			toolCallArgs, err := json.Marshal(tc.Function.Arguments)
			if err != nil {
				return fmt.Errorf("error marshalling tool call '%s' arguments: %w", toolCallID, err)
			}
			toolCall := streaming.NewToolCall(toolCallID, tc.Function.Name, string(toolCallArgs))
			if err := streaming.CallWithToolCall(ctx, opts.StreamingFunc, toolCall); err != nil {
				return fmt.Errorf("error calling streaming tool call '%s': %w", toolCallID, err)
			}
		}

		if response.Message.Content != "" {
			streamedResponse.WriteString(response.Message.Content)
		}
		streamedThinking.WriteString(response.Message.Thinking)
		if len(response.Message.ToolCalls) > 0 {
			streamedToolCalls = append(streamedToolCalls, response.Message.ToolCalls...)
		}

		finished = finished || response.Done
		if req.Stream == nil || !*req.Stream || response.Done {
			resp = response
			resp.Message = api.Message{
				Role:      "assistant",
				Content:   streamedResponse.String(),
				Thinking:  streamedThinking.String(),
				ToolCalls: streamedToolCalls,
			}
		}
		return nil
	}

	var received bool
	var callbackErr error
	err := o.client.Chat(ctx, req, func(response api.ChatResponse) error {
		received = true
		callbackErr = fn(response)
		return callbackErr
	})
	if err != nil && callbackErr == nil {
		err = streamError(ctx, received, finished, err)
	}
	// A stream the server closed without its final frame, as Ollama up to 0.34.0
	// does when it stops a model repeating itself, still delivered an answer:
	// keep the text that arrived instead of an empty one.
	if err != nil || !finished {
		resp.Message = api.Message{
			Role:      "assistant",
			Content:   streamedResponse.String(),
			Thinking:  streamedThinking.String(),
			ToolCalls: streamedToolCalls,
		}
	}
	return resp, err
}

var serverMessage = reflect.TypeOf(errors.New(""))

func streamError(ctx context.Context, received, finished bool, err error) error {
	if finished {
		return nil
	}
	if !received && !isUndecodedLine(err) {
		return err
	}
	if ctx.Err() == nil && isServerMessage(err) {
		return fmt.Errorf("%w: %w", llms.ErrStreamFailed, err)
	}
	return streamend.Incomplete(ctx, err)
}

func isServerMessage(err error) bool {
	return reflect.TypeOf(err) == serverMessage &&
		!errors.Is(err, io.ErrUnexpectedEOF) &&
		!errors.Is(err, bufio.ErrTooLong) &&
		!isUndecodedLine(err)
}

func isUndecodedLine(err error) bool {
	return strings.HasPrefix(strings.TrimSpace(err.Error()), "{")
}

// createContentResponse creates a LangChain content response from Ollama response.
func isEmptyChoice(choice *llms.ContentChoice) bool {
	return choice.Content == "" && len(choice.ToolCalls) == 0 && choice.Reasoning.IsEmpty()
}

func (o *LLM) createContentResponse(resp api.ChatResponse) *llms.ContentResponse {
	contentReasoning, content := reasoning.SplitContentWithReasoning(resp.Message.Content)
	contentReasoning.Content += resp.Message.Thinking
	if !contentReasoning.IsEmpty() {
		contentReasoning.WrittenBy(resp.Model)
	}
	choices := []*llms.ContentChoice{
		{
			Content:    content,
			Reasoning:  contentReasoning,
			StopReason: resp.DoneReason,
			Truncated:  llms.IsTruncated(resp.DoneReason),
			GenerationInfo: map[string]any{
				"CompletionTokens": resp.EvalCount,
				"PromptTokens":     resp.PromptEvalCount,
				"TotalTokens":      resp.EvalCount + resp.PromptEvalCount,
			},
		},
	}
	if resp.PromptEvalCachedCount != nil {
		choices[0].GenerationInfo["CacheReadInputTokens"] = *resp.PromptEvalCachedCount
	}

	for _, tc := range resp.Message.ToolCalls {
		choices[0].ToolCalls = append(choices[0].ToolCalls, llms.ToolCall{
			ID:   makeToolCallID(tc.Function.Index, tc.Function.Name),
			Type: "function",
			FunctionCall: &llms.FunctionCall{
				Name:      tc.Function.Name,
				Arguments: tc.Function.Arguments.String(),
			},
		})
	}

	return &llms.ContentResponse{Choices: choices}
}

func (o *LLM) CreateEmbedding(ctx context.Context, inputTexts []string) ([][]float32, error) {
	// Pull model if enabled
	if o.options.pullModel {
		if err := o.pullModelIfNeeded(ctx, o.options.model); err != nil {
			return nil, err
		}
	}

	embeddings := [][]float32{}

	for _, input := range inputTexts {
		req := &api.EmbeddingRequest{
			Prompt: input,
			Model:  o.options.model,
		}
		if o.options.keepAlive != nil {
			req.KeepAlive = &api.Duration{Duration: *o.options.keepAlive}
		}

		eResp, err := o.client.Embeddings(ctx, req)
		if err != nil {
			return nil, err
		}

		if len(eResp.Embedding) == 0 {
			return nil, ErrEmptyResponse
		}

		embedding := make([]float32, len(eResp.Embedding))
		for i, val := range eResp.Embedding {
			embedding[i] = float32(val)
		}

		embeddings = append(embeddings, embedding)
	}

	if len(inputTexts) != len(embeddings) {
		return embeddings, ErrIncompleteEmbedding
	}

	return embeddings, nil
}

func typeToRole(typ llms.ChatMessageType) string {
	switch typ {
	case llms.ChatMessageTypeSystem:
		return "system"
	case llms.ChatMessageTypeAI:
		return "assistant"
	case llms.ChatMessageTypeHuman:
		fallthrough
	case llms.ChatMessageTypeGeneric:
		return "user"
	case llms.ChatMessageTypeFunction:
		return "function"
	case llms.ChatMessageTypeTool:
		return "tool"
	default:
		return ""
	}
}

func makeOllamaOptionsFromOptions(ollamaOptions api.Options, opts llms.CallOptions) (map[string]any, error) {
	if opts.MaxTokens == nil && ollamaOptions.NumPredict == 0 {
		ollamaOptions.NumPredict = llms.DefaultMaxTokens
	}

	raw, err := json.Marshal(ollamaOptions)
	if err != nil {
		return nil, fmt.Errorf("error marshalling ollama options: %w", err)
	}

	var result map[string]any
	if err := json.Unmarshal(raw, &result); err != nil {
		return nil, fmt.Errorf("error unmarshalling ollama options: %w", err)
	}

	setIfAsked(result, "num_predict", opts.MaxTokens)
	setIfAsked(result, "temperature", opts.Temperature)
	setIfAsked(result, "top_k", opts.TopK)
	setIfAsked(result, "top_p", opts.TopP)
	setIfAsked(result, "min_p", opts.MinP)
	setIfAsked(result, "seed", opts.Seed)
	setIfAsked(result, "repeat_penalty", opts.RepetitionPenalty)
	setIfAsked(result, "frequency_penalty", opts.FrequencyPenalty)
	setIfAsked(result, "presence_penalty", opts.PresencePenalty)
	if len(opts.StopWords) > 0 {
		result["stop"] = opts.StopWords
	}

	return result, nil
}

func setIfAsked[T any](options map[string]any, field string, value *T) {
	if value != nil {
		options[field] = *value
	}
}

// pullModelIfNeeded pulls the model if it's not already available.
func (o *LLM) pullModelIfNeeded(ctx context.Context, model string) error {
	// Try to use the model first. If it fails with a model not found error,
	// then pull the model.
	// This is a simple implementation. In production, you might want to
	// implement a more sophisticated check (e.g., using a list endpoint).

	// Apply timeout if configured
	pullCtx := ctx
	if o.options.pullTimeout > 0 {
		var cancel context.CancelFunc
		pullCtx, cancel = context.WithTimeoutCause(ctx, o.options.pullTimeout, ErrPullTimeout)
		defer func() {
			if cancel != nil {
				cancel()
			}
		}()
	}

	// For now, we'll just pull the model without checking.
	// This ensures the model is available but may result in unnecessary pulls.
	stream := false
	req := &api.PullRequest{
		Model:  model,
		Stream: &stream,
	}
	progress := func(_ api.ProgressResponse) error {
		return nil
	}
	if o.options.pullProgressFunc != nil {
		progress = o.options.pullProgressFunc
	}

	err := o.client.Pull(pullCtx, req, progress)
	if err != nil {
		// Check if the error is due to context timeout
		if errors.Is(err, context.DeadlineExceeded) {
			return err
		}
		// Check if the context has a cause
		if cause := context.Cause(pullCtx); cause != nil {
			return fmt.Errorf("%w: %w", cause, err)
		}
	}
	return err
}

func makeToolCallID(index int, name string) string { //nolint:gosec
	hash := crc32.NewIEEE().Sum([]byte(name))
	encHash := hex.EncodeToString(hash)
	return fmt.Sprintf("ollama-%s-%d", encHash, index)
}

func parseToolCallID(id string) int { //nolint:gosec
	fallback := func() int {
		hash := crc32.NewIEEE()
		hash.Write([]byte(id))
		return int(hash.Sum32())
	}

	parts := strings.Split(id, "-")
	if len(parts) != 3 {
		return fallback()
	}

	index, err := strconv.Atoi(parts[2])
	if err != nil {
		return fallback()
	}

	return index
}
