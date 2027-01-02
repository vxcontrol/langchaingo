# How to configure different LLM providers

This guide shows you how to configure and use different LLM providers with LangChainGo.

## OpenAI

### Basic configuration

```go
import "github.com/vxcontrol/langchaingo/llms/openai"

// Using environment variable OPENAI_API_KEY
llm, err := openai.New()

// Or with explicit API key
llm, err := openai.New(openai.WithToken("your-api-key"))
```

### Advanced configuration

```go
llm, err := openai.New(
    openai.WithToken("your-api-key"),
    openai.WithModel("gpt-4o"), // Specify model
    openai.WithBaseURL("https://custom-endpoint.com"), // Custom endpoint
    openai.WithOrganization("org-id"), // Organization ID
    openai.WithAPIVersion("2023-12-01"), // API version
)
```

### Azure OpenAI

```go
import "github.com/vxcontrol/langchaingo/llms/openai"

llm, err := openai.New(
    openai.WithToken("your-azure-api-key"),
    openai.WithBaseURL("https://your-resource.openai.azure.com"),
    openai.WithAPIVersion("2023-12-01-preview"),
    openai.WithAPIType(openai.APITypeAzure),
)
```

## Anthropic

### Basic configuration

```go
import "github.com/vxcontrol/langchaingo/llms/anthropic"

// Using environment variable ANTHROPIC_API_KEY
llm, err := anthropic.New()

// Or with explicit API key
llm, err := anthropic.New(anthropic.WithToken("your-api-key"))
```

### Model selection

```go
llm, err := anthropic.New(
    anthropic.WithModel("claude-sonnet-5-5"),
    anthropic.WithToken("your-api-key"),
)
```

## Google AI (Gemini)

### Basic configuration

```go
import (
    "context"
    "github.com/vxcontrol/langchaingo/llms/googleai"
)

// Using environment variable GOOGLE_API_KEY
llm, err := googleai.New(context.Background())

// Or with explicit API key
llm, err := googleai.New(
    context.Background(),
    googleai.WithAPIKey("your-api-key"),
)
```

### Model configuration

```go
llm, err := googleai.New(
    context.Background(),
    googleai.WithDefaultModel("gemini-3.8-flash"),
    googleai.WithAPIKey("your-api-key"),
)
```

## Vertex AI

### Basic configuration

```go
import (
    "context"
    "github.com/vxcontrol/langchaingo/llms/googleai"
    "github.com/vxcontrol/langchaingo/llms/googleai/vertex"
)

llm, err := vertex.New(
    context.Background(),
    googleai.WithCloudProject("your-project-id"),
    googleai.WithCloudLocation("us-central1"),
)
```

### With service account

```go
import (
    "context"
    "github.com/vxcontrol/langchaingo/llms/googleai"
    "github.com/vxcontrol/langchaingo/llms/googleai/vertex"
)

llm, err := vertex.New(
    context.Background(),
    googleai.WithCloudProject("your-project-id"),
    googleai.WithCloudLocation("us-central1"),
    googleai.WithCredentialsFile("path/to/service-account.json"),
)
```

## Local Models (Ollama)

### Basic configuration

```go
import "github.com/vxcontrol/langchaingo/llms/ollama"

// Default configuration (localhost:11434)
llm, err := ollama.New(ollama.WithModel("llama2"))

// Custom server
llm, err := ollama.New(
    ollama.WithServerURL("http://custom-server:11434"),
    ollama.WithModel("codellama"),
)
```

## Hugging Face

### Basic configuration

```go
import "github.com/vxcontrol/langchaingo/llms/huggingface"

// Using environment variable HF_TOKEN
llm, err := huggingface.New()

// Or with explicit token
llm, err := huggingface.New(huggingface.WithToken("your-hf-token"))
```

### Model selection

```go
llm, err := huggingface.New(
    huggingface.WithModel("meta-llama/Llama-3.1-8B-Instruct"),
    huggingface.WithToken("your-hf-token"),
)
```

## Base URLs

A gateway or a server of your own takes the place of the vendor's address. The packages differ in what the address holds:

| Package | Option | Form |
|---------|--------|------|
| `openai` | `openai.WithBaseURL` | with the version: `https://gateway.example.com/v1` |
| `anthropic` | `anthropic.WithBaseURL` | with the version, unlike `ANTHROPIC_BASE_URL` of Anthropic's own SDKs: `https://gateway.example.com/v1` |
| `googleai` | `googleai.WithEndpoint` | without the version: `https://gateway.example.com` |
| `ollama` | `ollama.WithServerURL` | the server itself: `http://localhost:11434` |

An address of the wrong form answers with a 404.

## Environment variables

Set up your environment with the appropriate API keys:

```bash
# OpenAI
export OPENAI_API_KEY="sk-..."

# Anthropic
export ANTHROPIC_API_KEY="sk-ant-..."

# Google AI
export GOOGLE_API_KEY="AI..."

# Hugging Face
export HF_TOKEN="hf_..."

# Vertex AI (using Application Default Credentials)
export GOOGLE_APPLICATION_CREDENTIALS="path/to/service-account.json"
```

## Provider-specific features

### OpenAI functions

```go
tools := []llms.Tool{
    {
        Type: "function",
        Function: &llms.FunctionDefinition{
            Name:        "get_weather",
            Description: "Get current weather",
            Parameters: map[string]any{
                "type": "object",
                "properties": map[string]any{
                    "location": map[string]any{
                        "type":        "string",
                        "description": "City name",
                    },
                },
                "required": []string{"location"},
            },
        },
    },
}

response, err := llm.GenerateContent(ctx, messages, llms.WithTools(tools))
```

### Anthropic system messages

```go
messages := []llms.MessageContent{
    llms.TextParts(llms.ChatMessageTypeSystem, "You are a helpful assistant."),
    llms.TextParts(llms.ChatMessageTypeHuman, "Hello!"),
}
```

### Reasoning (thinking)

Reasoning-capable models (OpenAI o-series/GPT-5, Anthropic Claude extended thinking, Gemini 2.5/3.x, and others) are controlled with provider-neutral options. The adapter resolves the wire form the vendor documents for the target model:

```go
// Effort-based reasoning (token budget of 0 lets the model choose).
resp, err := llm.GenerateContent(ctx, messages,
    llms.WithReasoning(llms.ReasoningMedium, 0),
)

// Adaptive reasoning on the newest generations (e.g. Claude 4.6+).
resp, err = llm.GenerateContent(ctx, messages,
    llms.WithAdaptiveReasoning(llms.ReasoningHigh),
)

// Turn thinking off where the model allows disabling it.
resp, err = llm.GenerateContent(ctx, messages, llms.WithReasoningDisabled())
```

A version the adapter does not list takes the rules of the newest listed release below it, and `resp.Warnings` names that release. Where the vendor's API reports what the version takes, that comes first. A call with an option that only the release refuses still goes out, so the vendor may refuse it.

### What the model did not take

An option the model does not take is dropped, clamped or replaced, and the call goes on. `resp.Warnings` lists each of them:

```go
resp, err := llm.GenerateContent(ctx, messages, llms.WithTemperature(0.2))
if err != nil {
    log.Fatal(llms.WarningsOf(err), err)
}
for _, warning := range resp.Warnings {
    log.Println(warning) // drop: WithTemperature asked 0.2, WithTemperature sent nothing on …
}
```

### A loop with tools

`ContentChoice.Message()` is the model's turn as the history needs it, the thinking a vendor wants back included. The results follow, one message each:

```go
choice := resp.Choices[0]
if choice.Truncated && len(choice.ToolCalls) > 0 {
    log.Fatal("the answer was cut inside a call: ask again with a higher llms.WithMaxTokens")
}
messages = append(messages, choice.Message())
for _, call := range choice.ToolCalls {
    messages = append(messages, llms.MessageContent{
        Role: llms.ChatMessageTypeTool,
        Parts: []llms.ContentPart{llms.ToolCallResponse{
            ToolCallID: call.ID,
            Name:       call.FunctionCall.Name,
            Content:    runTool(call.FunctionCall.Name, call.FunctionCall.Arguments),
        }},
    })
}
```

DeepSeek, Kimi, GLM, Qwen, MiniMax and Mistral read their earlier thinking from the history only when the client is built with `openai.WithPreserveReasoningContent()`; without it the turns go back without their thinking, and DeepSeek refuses a tool loop another vendor's model began.

An answer cut by the output limit ends inside its last tool call, and some vendors close the JSON of that call: `choice.Truncated` tells it, and such a turn is neither run nor kept in the history.

### Saving a conversation and changing the vendor

`[]llms.MessageContent` goes through `json.Marshal` and back whole, and any vendor continues it: each door sends its own thinking back and leaves out what only another vendor can read: signatures and encrypted blocks. The readable thinking of another model goes on where the target takes one back: through the ollama door, to a model other than Claude through the Bedrock Converse door, and through the openai door with `WithPreserveReasoningContent()`; `llms.WithoutReasoning` takes it out. Newer Claude models bind their thinking to the system prompt, the tools and every earlier message, and the reasoning of the Responses API is encrypted for the organization or the Azure resource that made it. When one of them changes, the call may fail with `*llms.ErrHistoryRejected`, and the history without its thinking goes through:

```go
var rejected *llms.ErrHistoryRejected
if errors.As(err, &rejected) {
    resp, err = llm.GenerateContent(ctx, llms.WithoutReasoning(messages), options...)
}
```

### Structured output

Request schema-constrained JSON with a provider-neutral option. The SDK sends the
schema through each provider's native structured-output mechanism and validates the
response against the original schema:

```go
schema := json.RawMessage(`{
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": false
}`)

resp, err := llm.GenerateContent(ctx, messages,
    llms.WithStructuredOutput(llms.StructuredOutputConfig{
        Name:   "answer_schema",
        Schema: schema,
    }),
)
```

### Streaming responses

```go
// Works with most providers. The callback receives a streaming.Chunk
// (import "github.com/vxcontrol/langchaingo/llms/streaming").
response, err := llm.GenerateContent(
    ctx,
    messages,
    llms.WithStreamingFunc(func(ctx context.Context, chunk streaming.Chunk) error {
        switch chunk.Type {
        case streaming.ChunkTypeText:
            fmt.Print(chunk.Content)
        case streaming.ChunkTypeReasoning:
            fmt.Print(chunk.Reasoning.Content)
        }
        return nil
    }),
)
```

## Error handling

`llms.ErrorCodeOf` reads what went wrong from the error a call returns, the same way for `openai`, `anthropic` and `googleai`:

```go
response, err := llm.GenerateContent(ctx, messages)
switch llms.ErrorCodeOf(err) {
case llms.ErrCodeRateLimit:
    var answer *llms.APIError
    if errors.As(err, &answer) && answer.RetryAfter > 0 {
        time.Sleep(answer.RetryAfter) // the pause the vendor asks for
    }
    // Retry...
case llms.ErrCodeQuotaExceeded:
    log.Fatal("no money or quota left, a retry does not help: ", err)
case llms.ErrCodeTokenLimit:
    // Shorten the conversation...
case llms.ErrCodeContentFilter:
    // The model or its filter refused...
}
```

A stream that breaks off returns an error that wraps `llms.ErrIncompleteStream`, or `llms.ErrStreamFailed` when the vendor reported a failure inside it; the response beside the error holds what arrived. `llms.ErrToolCallUnparsed` is a tool call the vendor failed to read and left in the text, as MiniMax-M3 does now and then: ask again. An answer cut by the output limit is no error: see `ContentChoice.Truncated` or ask for one with `llms.WithFailOnTruncation()`.

`MapError` of the provider's package (`openai`, `anthropic`, `bedrock`, `googleai`, `mistral`) also reads the texts of errors without a type and returns an error for `errors.Is(err, llms.ErrRateLimit)`.

## Best practices

1. **Use environment variables**: Store API keys securely in environment variables
2. **Handle rate limits**: Implement retry logic with exponential backoff
3. **Model selection**: Choose the right model for your use case and budget
4. **Error handling**: Implement robust error handling for different failure modes
5. **Resource management**: Use context for timeouts and cancellation
6. **Testing**: Use mock providers for testing (see testing guide)

## Provider comparison

| Provider | Strengths | Use cases |
|----------|-----------|-----------|
| OpenAI | High quality, function calling | General purpose, agents |
| Anthropic | Safety, long context | Research, content analysis |
| Google AI | Free tier, fast | Experimentation, mobile apps |
| Vertex AI | Enterprise features | Production, compliance |
| Ollama | Privacy, offline | Local development, sensitive data |
| Hugging Face | Open models, variety | Research, experimentation |