package mistral

import (
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"math"
	"math/big"
	"os"
	"strings"

	"github.com/vxcontrol/langchaingo/callbacks"
	"github.com/vxcontrol/langchaingo/internal/streamend"
	"github.com/vxcontrol/langchaingo/internal/toolcall"
	"github.com/vxcontrol/langchaingo/internal/vendorerr"
	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
	"github.com/vxcontrol/langchaingo/llms/streaming"

	sdk "github.com/gage-technologies/mistral-go"
)

// Model encapsulates an instantiated Mistral client, the client options used to instantiate the client, and a callback handler provided by Langchain Go.
type Model struct {
	client           *sdk.MistralClient
	clientOptions    *clientOptions
	CallbacksHandler callbacks.Handler
}

// Assertion to ensure the Mistral `Model` type conforms to the langchaingo llms.Model interface.
var _ llms.Model = (*Model)(nil)

// Instantiates a new Mistral Model.
func New(opts ...Option) (*Model, error) {
	options := &clientOptions{
		apiKey:     os.Getenv("MISTRAL_API_KEY"),
		endpoint:   sdk.Endpoint,
		maxRetries: sdk.DefaultMaxRetries,
		timeout:    sdk.DefaultTimeout,
		model:      defaultModel,
	}

	for _, opt := range opts {
		opt(options)
	}

	handler := options.callbacksHandler
	if handler == nil {
		handler = callbacks.SimpleHandler{}
	}

	return &Model{
		clientOptions:    options,
		client:           sdk.NewMistralClient(options.apiKey, options.endpoint, options.maxRetries, options.timeout),
		CallbacksHandler: handler,
	}, nil
}

// Call implements the langchaingo llms.Model interface.
func (m *Model) Call(ctx context.Context, prompt string, options ...llms.CallOption) (string, error) {
	return llms.GenerateFromSinglePrompt(ctx, m, prompt, options...)
}

// GenerateContent implements the langchaingo llms.Model interface.
func (m *Model) GenerateContent(ctx context.Context, langchainMessages []llms.MessageContent, options ...llms.CallOption) (resp *llms.ContentResponse, err error) { //nolint:lll,nonamedreturns
	if m.CallbacksHandler != nil {
		m.CallbacksHandler.HandleLLMGenerateContentStart(ctx, langchainMessages)
		defer func() {
			if err != nil {
				m.CallbacksHandler.HandleLLMError(ctx, err)
			} else {
				m.CallbacksHandler.HandleLLMGenerateContentEnd(ctx, resp)
			}
		}()
	}

	langchainMessages = llms.WithoutCacheMarkers(langchainMessages)
	callOptions := resolveDefaultOptions(sdk.DefaultChatRequestParams, m.clientOptions)
	setCallOptions(options, callOptions)
	if err := callOptions.ValidateReasoning(); err != nil {
		return nil, err
	}
	if err := llms.CheckToolCalls(langchainMessages); err != nil {
		return nil, err
	}
	warn := &llms.Warnings{}
	toolsSent, err := warn.ToolsWithAFunction(callOptions.GetModel(), callOptions.Tools)
	if err != nil {
		return nil, err
	}
	callOptions.Tools = toolsSent
	if model := callOptions.GetModel(); callOptions.Reasoning.IsDisabled() &&
		reasoning.ResolveOff(model, reasoning.ProviderUnknown) == reasoning.OffUnsupported &&
		warn.KeepOffRefusal(model, reasoning.OffOmit) {
		return nil, &reasoning.ErrReasoningOffUnsupported{Model: model}
	}

	chatOpts, err := mistralChatParamsFromCallOptions(callOptions)
	if err != nil {
		return nil, err
	}

	messages, err := convertToMistralChatMessages(langchainMessages)
	if err != nil {
		return nil, err
	}

	reportMistralOptions(warn, callOptions.GetModel(), callOptions, len(chatOpts.Tools) > 0)

	if callOptions.StreamingFunc != nil {
		resp, err = generateStreamingContent(ctx, m, callOptions, messages, chatOpts)
	} else {
		resp, err = generateNonStreamingContent(m, callOptions, messages, chatOpts)
	}
	if resp != nil {
		resp.Warnings = warn.List()
	}
	return resp, err
}

func setCallOptions(options []llms.CallOption, callOpts *llms.CallOptions) {
	for _, opt := range options {
		opt(callOpts)
	}
}

func resolveDefaultOptions(sdkDefaults sdk.ChatRequestParams, c *clientOptions) *llms.CallOptions {
	// Supported models: https://docs.mistral.ai/platform/endpoints/
	// TODO: Mistral also supports ResponseType, which, when set to "json", ensures the model's output is strictly a JSON object.
	// Question: Should `ResponseType` be made a part of llms.CallOptions and pulled whenever Call or GenerateContent is called?
	// The following llms.CallOptions are not supported at the moment by mistral SDK:
	// MinLength, MaxLength,N (how many chat completion choices to generate for each input message), RepetitionPenalty, FrequencyPenalty, and PresencePenalty.
	return &llms.CallOptions{
		Model: &c.model,
		// MaxTokens is the maximum number of tokens to generate.
		MaxTokens: &sdkDefaults.MaxTokens,
		// Temperature is the temperature for sampling, between 0 and 1.
		Temperature: &sdkDefaults.Temperature,
		// TopP is the cumulative probability for top-p sampling.
		TopP: &sdkDefaults.TopP,
		// Function defitions to include in the request.
		Functions: make([]llms.FunctionDefinition, 0),
	}
}

func mistralChatParamsFromCallOptions(callOpts *llms.CallOptions) (sdk.ChatRequestParams, error) {
	chatOpts := sdk.DefaultChatRequestParams
	chatOpts.MaxTokens = callOpts.GetMaxTokens()
	chatOpts.Temperature = callOpts.GetTemperature()
	chatOpts.TopP = callOpts.GetTopP()
	seed, err := seedForRequest(callOpts)
	if err != nil {
		return sdk.ChatRequestParams{}, err
	}
	chatOpts.RandomSeed = seed
	if callOpts.GetJSONMode() {
		chatOpts.ResponseFormat = sdk.ResponseFormatJsonObject
	}
	if len(callOpts.Tools) > 0 {
		for _, tool := range callOpts.Tools {
			chatOpts.Tools = append(chatOpts.Tools, sdk.Tool{
				Type: "function",
				Function: sdk.Function{
					Name:        tool.Function.Name,
					Description: tool.Function.Description,
					Parameters:  toolcall.Schema(tool.Function.Parameters),
				},
			})
		}
	} else {
		for _, function := range callOpts.Functions {
			chatOpts.Tools = append(chatOpts.Tools, sdk.Tool{
				Type: "function",
				Function: sdk.Function{
					Name:        function.Name,
					Description: function.Description,
					Parameters:  toolcall.Schema(function.Parameters),
				},
			})
		}
	}
	if len(chatOpts.Tools) > 0 || !llms.ForcesToolUse(callOpts.ToolChoice) {
		chatOpts.ToolChoice = mistralToolChoice(callOpts.ToolChoice)
	}
	return chatOpts, nil
}

func seedForRequest(callOpts *llms.CallOptions) (int, error) {
	if callOpts.Seed != nil {
		return *callOpts.Seed, nil
	}
	n, err := rand.Int(rand.Reader, big.NewInt(math.MaxInt32))
	if err != nil {
		return 0, fmt.Errorf("mistral: drawing a seed: %w", err)
	}
	return int(n.Int64()), nil
}

func generateNonStreamingContent(m *Model, callOptions *llms.CallOptions, messages []sdk.ChatMessage, chatOpts sdk.ChatRequestParams) (*llms.ContentResponse, error) {
	res, err := m.client.Chat(callOptions.GetModel(), messages, &chatOpts)
	if err != nil {
		return nil, vendorerr.Unsent(err)
	}

	if len(res.Choices) < 1 {
		return nil, errors.New("unexpected response from Mistral SDK, length of the Choices slice must be greater than or equal 1")
	}

	langchainContentResponse := &llms.ContentResponse{
		Choices: make([]*llms.ContentChoice, 0),
	}
	for idx, choice := range res.Choices {
		langchainContentResponse.Choices = append(langchainContentResponse.Choices, &llms.ContentChoice{
			Content:    choice.Message.Content,
			StopReason: string(choice.FinishReason),
			Truncated:  llms.IsTruncated(string(choice.FinishReason)),
			GenerationInfo: map[string]any{
				"created": res.Created,
				"model":   res.Model,
				"usage":   res.Usage,
			},
		})
		toolCalls := choice.Message.ToolCalls
		if len(toolCalls) > 0 {
			langchainContentResponse.Choices[idx].FuncCall = (*llms.FunctionCall)(&toolCalls[0].Function)
			for _, tool := range toolCalls {
				langchainContentResponse.Choices[0].ToolCalls = append(langchainContentResponse.Choices[0].ToolCalls, llms.ToolCall{
					ID:   tool.Id,
					Type: string(tool.Type),
					FunctionCall: &llms.FunctionCall{
						Name:      tool.Function.Name,
						Arguments: tool.Function.Arguments,
					},
				})
			}
		}
	}
	for _, choice := range langchainContentResponse.Choices {
		if choice.StopReason == string(sdk.FinishReasonError) {
			return langchainContentResponse, fmt.Errorf("%w: finish_reason %q", llms.ErrStreamFailed, choice.StopReason)
		}
	}
	if err := llms.CheckTruncation(langchainContentResponse, *callOptions); err != nil {
		return langchainContentResponse, err
	}

	return langchainContentResponse, nil
}

func generateStreamingContent(ctx context.Context, m *Model, callOptions *llms.CallOptions, messages []sdk.ChatMessage, chatOpts sdk.ChatRequestParams) (*llms.ContentResponse, error) {
	chatResChan, err := startStream(ctx, func() (<-chan sdk.ChatCompletionStreamResponse, error) {
		return m.client.ChatStream(callOptions.GetModel(), messages, &chatOpts)
	})
	if err != nil {
		return nil, vendorerr.Unsent(err)
	}
	langchainContentResponse := &llms.ContentResponse{
		Choices: make([]*llms.ContentChoice, 1),
	}
	langchainContentResponse.Choices[0] = &llms.ContentChoice{
		Content:        "",
		GenerationInfo: map[string]any{},
	}
	defer streaming.CallWithDone(ctx, callOptions.StreamingFunc) //nolint:errcheck

	var streamedContent strings.Builder
	defer func() { langchainContentResponse.Choices[0].Content = streamedContent.String() }()

	choice := langchainContentResponse.Choices[0]
	var readErr error
Stream:
	for {
		var chatResChunk sdk.ChatCompletionStreamResponse
		var open bool
		select {
		case <-ctx.Done():
			go drain(chatResChan)
			break Stream
		case chatResChunk, open = <-chatResChan:
		}
		if !open {
			break
		}
		if chatResChunk.Error != nil {
			go drain(chatResChan)
			readErr = chatResChunk.Error
			break
		}
		text := applyStreamChunk(choice, &streamedContent, chatResChunk)
		if err := streaming.CallWithText(ctx, callOptions.StreamingFunc, text); err != nil {
			go drain(chatResChan)
			return langchainContentResponse, err
		}
	}

	switch choice.StopReason {
	case "":
		return langchainContentResponse, streamend.Incomplete(ctx, readErr)
	case string(sdk.FinishReasonError):
		return langchainContentResponse, fmt.Errorf("%w: finish_reason %q", llms.ErrStreamFailed, choice.StopReason)
	}
	if err := llms.CheckTruncation(langchainContentResponse, *callOptions); err != nil {
		return langchainContentResponse, err
	}

	return langchainContentResponse, nil
}

func applyStreamChunk(
	choice *llms.ContentChoice, streamed *strings.Builder, chunk sdk.ChatCompletionStreamResponse,
) string {
	if chunk.Created != 0 {
		choice.GenerationInfo["created"] = chunk.Created
	}
	if chunk.Model != "" {
		choice.GenerationInfo["model"] = chunk.Model
	}
	if chunk.Usage.TotalTokens != 0 {
		choice.GenerationInfo["usage"] = chunk.Usage
	}
	text := ""
	for _, streamChoice := range chunk.Choices {
		text += streamChoice.Delta.Content
		streamed.WriteString(streamChoice.Delta.Content)
		if streamChoice.FinishReason != "" {
			choice.StopReason = string(streamChoice.FinishReason)
			choice.Truncated = llms.IsTruncated(string(streamChoice.FinishReason))
		}
		if len(streamChoice.Delta.ToolCalls) > 0 {
			choice.FuncCall = (*llms.FunctionCall)(&streamChoice.Delta.ToolCalls[0].Function)
			for _, tool := range streamChoice.Delta.ToolCalls {
				choice.ToolCalls = append(choice.ToolCalls, llms.ToolCall{
					ID:   tool.Id,
					Type: string(tool.Type),
					FunctionCall: &llms.FunctionCall{
						Name:      tool.Function.Name,
						Arguments: tool.Function.Arguments,
					},
				})
			}
		}
	}
	return text
}

func startStream(
	ctx context.Context, start func() (<-chan sdk.ChatCompletionStreamResponse, error),
) (<-chan sdk.ChatCompletionStreamResponse, error) {
	type started struct {
		chunks <-chan sdk.ChatCompletionStreamResponse
		err    error
	}
	result := make(chan started, 1)
	go func() {
		chunks, err := start()
		result <- started{chunks: chunks, err: err}
	}()
	select {
	case <-ctx.Done():
		go func() {
			if s := <-result; s.err == nil {
				drain(s.chunks)
			}
		}()
		if cause := context.Cause(ctx); !errors.Is(cause, ctx.Err()) {
			return nil, fmt.Errorf("%w: %w", ctx.Err(), cause)
		}
		return nil, ctx.Err()
	case s := <-result:
		return s.chunks, s.err
	}
}

func drain(chunks <-chan sdk.ChatCompletionStreamResponse) {
	for range chunks {
	}
}

func convertToMistralChatMessages(langchainMessages []llms.MessageContent) ([]sdk.ChatMessage, error) {
	messages := make([]sdk.ChatMessage, 0)
	for _, msg := range langchainMessages {
		for _, part := range msg.Parts {
			switch p := part.(type) {
			case llms.TextContent:
				chatMsg := sdk.ChatMessage{Content: p.Text, Role: string(msg.Role)}
				setMistralChatMessageRole(&msg, &chatMsg) // #nosec G601
				if chatMsg.Content != "" && chatMsg.Role != "" {
					messages = append(messages, chatMsg)
				}
			case llms.ToolCallResponse:
				chatMsg := sdk.ChatMessage{Role: string(msg.Role), Content: p.Content}
				setMistralChatMessageRole(&msg, &chatMsg) // #nosec G601
				messages = append(messages, chatMsg)
			case llms.ToolCall:
				chatMsg := sdk.ChatMessage{Role: string(msg.Role), ToolCalls: []sdk.ToolCall{{Id: p.ID, Type: sdk.ToolTypeFunction, Function: sdk.FunctionCall{Name: p.FunctionCall.Name, Arguments: toolcall.Normalize(p.FunctionCall.Arguments)}}}}
				setMistralChatMessageRole(&msg, &chatMsg) // #nosec G601
				messages = append(messages, chatMsg)
			default:
				return nil, errors.New("unsupported content type encountered while preparing chat messages to send to mistral platform")
			}
		}
	}
	return messages, nil
}

func setMistralChatMessageRole(msg *llms.MessageContent, chatMsg *sdk.ChatMessage) {
	switch msg.Role {
	case llms.ChatMessageTypeAI:
		chatMsg.Role = "assistant"
	case llms.ChatMessageTypeGeneric, llms.ChatMessageTypeHuman:
		chatMsg.Role = "user"
	case llms.ChatMessageTypeFunction, llms.ChatMessageTypeTool:
		chatMsg.Role = "tool"
	case llms.ChatMessageTypeSystem:
		chatMsg.Role = "system"
	}
}

func mistralToolChoice(choice any) string {
	kind, _ := llms.ClassifyToolChoice(choice)
	switch kind {
	case llms.ToolChoiceAuto:
		return sdk.ToolChoiceAuto
	case llms.ToolChoiceNone:
		return sdk.ToolChoiceNone
	case llms.ToolChoiceAny:
		return sdk.ToolChoiceAny
	case llms.ToolChoiceNamed, llms.ToolChoiceUnset:
		return ""
	}
	return ""
}
