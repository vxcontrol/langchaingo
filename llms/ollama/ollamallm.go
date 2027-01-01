package ollama

import (
	"bufio"
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"net/url"
	"os"
	"reflect"
	"slices"
	"strings"

	"github.com/vxcontrol/langchaingo/callbacks"
	"github.com/vxcontrol/langchaingo/internal/modelinfo"
	"github.com/vxcontrol/langchaingo/internal/streamend"
	"github.com/vxcontrol/langchaingo/internal/toolcall"
	"github.com/vxcontrol/langchaingo/internal/vendorerr"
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
	server    *url.URL
	transport http.RoundTripper
}

// RoundTrip implements the http.RoundTripper interface.
// It adds the Authorization header and delegates to the wrapped transport.
func (a *authRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	isDowngraded := a.server.Scheme == "https" && req.URL.Scheme != "https"
	if isDowngraded || !strings.EqualFold(req.URL.Hostname(), a.server.Hostname()) {
		return a.transport.RoundTrip(req) // a redirect took the request off https or to another server
	}
	// Clone the request to avoid modifying the original
	clonedReq := req.Clone(req.Context())

	// Add Authorization header with Bearer token
	clonedReq.Header.Set("Authorization", "Bearer "+a.apiKey)

	// Use the wrapped transport to perform the actual request
	return a.transport.RoundTrip(clonedReq)
}

// bareStatusTripper writes the status of a refusal without a body into one: the client of
// the vendor reads the status beside the first line of the body alone.
type bareStatusTripper struct{ transport http.RoundTripper }

func (b bareStatusTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	resp, err := b.transport.RoundTrip(req)
	if err != nil || resp.StatusCode < http.StatusBadRequest {
		return resp, err
	}
	body := bufio.NewReader(resp.Body)
	if _, err := body.Peek(1); !errors.Is(err, io.EOF) {
		resp.Body = struct {
			io.Reader
			io.Closer
		}{body, resp.Body}
		return resp, nil
	}
	_ = resp.Body.Close()
	said, _ := json.Marshal(map[string]string{"error": resp.Status})
	resp.Body = io.NopCloser(bytes.NewReader(said))
	return resp, nil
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
	if o.err != nil {
		return nil, o.err
	}

	// Check for API key in environment variable if not set explicitly
	if o.apiKey == "" {
		if envKey := os.Getenv("OLLAMA_API_KEY"); envKey != "" {
			o.apiKey = envKey
		}
	}

	transport := o.httpClient.Transport
	if transport == nil {
		transport = http.DefaultTransport
	}
	if o.apiKey != "" {
		transport = &authRoundTripper{apiKey: o.apiKey, server: o.ollamaServerURL, transport: transport}
	}
	client := api.NewClient(o.ollamaServerURL, &http.Client{
		Transport:     bareStatusTripper{transport},
		CheckRedirect: o.httpClient.CheckRedirect,
		Jar:           o.httpClient.Jar,
		Timeout:       o.httpClient.Timeout,
	})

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

	messages = llms.WithoutCacheMarkers(messages)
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
			return nil, warn.Explain(err)
		}
		reportLostUsage(warn, model, resp)
		partial.Warnings = warn.List()
		return partial, err
	}

	response = o.createContentResponse(resp)
	reportLostUsage(warn, model, resp)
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

func reportLostUsage(warn *llms.Warnings, model string, resp api.ChatResponse) {
	if !resp.Done {
		warn.AddUsageLost(model, "the stream ended before its last frame, which holds the token counts")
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
			if last := len(results) - 1; last >= 0 {
				results[last].Images = append(results[last].Images, pt.Data)
				continue
			}
			images = append(images, pt.Data)
		case llms.ToolCall:
			tc, err := convertToolCall(pt, len(toolCalls))
			if err != nil {
				return nil, err
			}
			toolCalls = append(toolCalls, tc)
			if thinking == "" && pt.Reasoning != nil {
				thinking = pt.Reasoning.Content
			}
		case llms.ToolCallResponse:
			results = append(results, api.Message{Role: "tool", ToolName: pt.Name, ToolCallID: pt.ToolCallID, Content: pt.Content})
		default:
			return nil, errors.New("only support Text and BinaryContent parts right now")
		}
	}

	if len(results) > 0 && text == "" && len(toolCalls) == 0 {
		results[0].Images = append(images, results[0].Images...)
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
func convertToolCall(toolCall llms.ToolCall, index int) (api.ToolCall, error) {
	tc := api.ToolCall{
		ID:       toolCall.ID,
		Function: api.ToolCallFunction{Name: toolCall.FunctionCall.Name, Index: index},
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

	if !o.servesCloud(model) {
		req.Truncate = o.options.truncate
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
		if err := json.Unmarshal(jt, &tool); err != nil {
			// The vendor's type has no place for a schema that is true or false.
			if err := json.Unmarshal(withoutBooleanSchemas(jt), &tool); err != nil {
				return fmt.Errorf("error unmarshalling tool: %w", err)
			}
		}

		req.Tools[i] = tool
	}

	return nil
}

func withoutBooleanSchemas(tool []byte) []byte {
	var definition map[string]any
	_ = json.Unmarshal(tool, &definition)
	if function, ok := definition["function"].(map[string]any); ok {
		function["parameters"] = openSchema(function["parameters"])
	}
	opened, _ := json.Marshal(definition)
	return opened
}

func openSchema(schema any) any {
	if _, isBool := schema.(bool); isBool {
		return map[string]any{}
	}
	fields, _ := schema.(map[string]any)
	required, isList := fields["required"].([]any)
	if !isList {
		delete(fields, "required")
	}
	properties, _ := fields["properties"].(map[string]any)
	for _, name := range slices.Sorted(maps.Keys(properties)) {
		property, _ := properties[name].(map[string]any)
		if property["required"] == true && !slices.Contains(required, any(name)) {
			required = append(required, name)
			fields["required"] = required
		}
		properties[name] = openSchema(properties[name])
	}
	if variants, ok := fields["anyOf"].([]any); ok {
		for i, variant := range variants {
			variants[i] = openSchema(variant)
		}
	}
	return schema
}

func splitStreamed(splitter reasoning.ChunkContentSplitter, response api.ChatResponse) (text, thought string) {
	if response.Message.Thinking != "" {
		splitter.KeepInnerTags(response.Message.Thinking)
	}
	text, thought = splitter.Split(response.Message.Content)
	if response.Done {
		lastText, lastThought := splitter.Flush()
		text, thought = text+lastText+splitter.Quoted(), thought+lastThought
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
		received          bool
		finished          bool
		callbackErr       error
	)

	splitter := reasoning.NewChunkContentSplitter()
	callWithText := func(text, thought string) error {
		if err := streaming.CallWithReasoning(ctx, opts.StreamingFunc, &reasoning.ContentReasoning{Content: thought}); err != nil {
			return fmt.Errorf("error calling streaming reasoning: %w", err)
		}
		if err := streaming.CallWithText(ctx, opts.StreamingFunc, text); err != nil {
			return fmt.Errorf("error calling streaming text: %w", err)
		}
		return nil
	}
	fn := func(response api.ChatResponse) error {
		streamedResponse.WriteString(response.Message.Content)
		streamedThinking.WriteString(response.Message.Thinking)
		for i := range response.Message.ToolCalls {
			call := &response.Message.ToolCalls[i]
			call.ID = cmp.Or(call.ID, toolcall.NewID())
		}
		streamedToolCalls = append(streamedToolCalls, response.Message.ToolCalls...)
		finished = finished || response.Done
		if req.Stream == nil || !*req.Stream || response.Done {
			resp = response
		}

		if err := callWithText(splitStreamed(splitter, response)); err != nil {
			return err
		}
		for _, tc := range response.Message.ToolCalls {
			toolCallID := tc.ID
			toolCallArgs, err := json.Marshal(tc.Function.Arguments)
			if err != nil {
				return fmt.Errorf("error marshalling tool call '%s' arguments: %w", toolCallID, err)
			}
			toolCall := streaming.NewToolCall(toolCallID, tc.Function.Name, string(toolCallArgs))
			if err := streaming.CallWithToolCall(ctx, opts.StreamingFunc, toolCall); err != nil {
				return fmt.Errorf("error calling streaming tool call '%s': %w", toolCallID, err)
			}
		}

		return nil
	}

	err := o.client.Chat(ctx, req, func(response api.ChatResponse) error {
		if received && ctx.Err() != nil {
			return ctx.Err()
		}
		received = true
		callbackErr = fn(response)
		return callbackErr
	})
	if err != nil && callbackErr == nil {
		err = streamError(ctx, received, finished, vendorerr.Unsent(err))
	}
	if err == nil && !received {
		err = streamend.Incomplete(ctx, nil)
	}
	// A stream the server closed without its final frame, as Ollama up to 0.34.0
	// does when it stops a model repeating itself, still delivered an answer.
	if err == nil && !finished {
		text, thought := splitter.Flush()
		err = callWithText(text+splitter.Quoted(), thought)
	}
	resp.Message = api.Message{
		Role:      "assistant",
		Content:   streamedResponse.String(),
		Thinking:  streamedThinking.String(),
		ToolCalls: streamedToolCalls,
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
	return reflect.TypeOf(err) == serverMessage && !strings.HasPrefix(err.Error(), "http2: ") &&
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
	content, thought := strings.TrimSpace(resp.Message.Content), resp.Message.Thinking
	if thought == "" {
		split := reasoning.SplitContent
		if !resp.Done || llms.IsTruncated(resp.DoneReason) {
			split = reasoning.SplitCutContent
		}
		thought, content = split(content)
	}
	contentReasoning := &reasoning.ContentReasoning{Content: thought}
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
			ID:   tc.ID,
			Type: "function",
			FunctionCall: &llms.FunctionCall{
				Name:      tc.Function.Name,
				Arguments: tc.Function.Arguments.String(),
			},
		})
	}

	return &llms.ContentResponse{Choices: choices}
}

// embedTexts bounds one request: a server without a GPU takes seconds for a long text, and the
// timeout of the HTTP client counts for the request.
const embedTexts = 16

func (o *LLM) CreateEmbedding(ctx context.Context, inputTexts []string) ([][]float32, error) {
	// Pull model if enabled
	if o.options.pullModel {
		if err := o.pullModelIfNeeded(ctx, o.options.model); err != nil {
			return nil, err
		}
	}

	vectors := make([][]float32, 0, len(inputTexts))
	for texts := range slices.Chunk(inputTexts, embedTexts) {
		req := &api.EmbedRequest{Model: o.options.model, Input: texts}
		if o.options.keepAlive != nil {
			req.KeepAlive = &api.Duration{Duration: *o.options.keepAlive}
		}
		resp, err := o.client.Embed(ctx, req)
		if err != nil {
			return nil, vendorerr.Unsent(err)
		}
		if len(resp.Embeddings) != len(texts) {
			return nil, ErrIncompleteEmbedding
		}
		vectors = append(vectors, resp.Embeddings...)
	}
	if slices.ContainsFunc(vectors, func(vector []float32) bool { return len(vector) == 0 }) {
		return nil, ErrEmptyResponse
	}
	return vectors, nil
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

	err := vendorerr.Unsent(o.client.Pull(pullCtx, req, progress))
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
