# AWS Bedrock LLM Provider

Production-ready Go client for AWS Bedrock with support for 40+ models across 11 providers (Amazon, Anthropic, Meta, DeepSeek, OpenAI, Qwen, Mistral, Moonshot, Z.AI, MiniMax, NVIDIA).

## Architecture Overview

```mermaid
graph TB
    Client[Client Code] --> LLM[bedrock.LLM]
    LLM --> Processing[Message Processing]
    Processing --> Legacy[Legacy API Client]
    Processing --> Converse[Converse API Client]
    Legacy --> Anthropic[provider_anthropic.go]
    Legacy --> Nova[provider_nova.go]
    Legacy --> Others[provider_*.go]
    Converse --> ConverseClient[ConverseClient]
    Anthropic --> AWS[AWS SDK]
    Nova --> AWS
    Others --> AWS
    ConverseClient --> AWS
```

### Three-Layer Design

**Why this architecture?**

1. **Public API Layer** (`bedrockllm.go`)
   - Single entry point: `bedrock.LLM`
   - Hides complexity of dual API support
   - Manages automatic caching logic

2. **Message Processing Layer** (`processMessages()`)
   - Converts `llms.MessageContent` → `bedrockclient.Message`
   - Handles tool calls, reasoning, multimodal content
   - Applies automatic cache control insertion

3. **Internal Client Layer** (`internal/bedrockclient/`)
   - Provider-specific implementations
   - AWS SDK interaction
   - Response parsing and streaming

## Dual API Strategy

### Why Two APIs?

**Legacy API** (InvokeModel/InvokeModelWithResponseStream):
- Direct access to model-specific features
- Anthropic cache_control format support
- Narrower model compatibility: seven provider families are implemented — ai21, amazon,
  nova, anthropic, cohere, meta and deepseek. Any other model id answers
  "unsupported provider" on this path
- **Use when**: a provider-specific field has no Converse equivalent

**Converse API** (Converse/ConverseStream):
- Unified interface across all models
- Native cachePoint support (AWS SDK types)
- Better error handling
- **Use when**: Building new applications (recommended)

**Decision Point**: `useConverseAPI` flag in `LLM` struct

```mermaid
flowchart LR
    A[GenerateContent] --> B{useConverseAPI?}
    B -->|true| C[generateContentWithConverseAPI]
    B -->|false| D[generateContentWithLegacyAPI]
    C --> E[ConverseClient]
    D --> F[Provider Detection]
    F --> G[createAnthropicCompletion]
    F --> H[createNovaCompletion]
    F --> I[create*Completion]
```

## Automatic Prompt Caching

### How It Works

**Challenge**: Anthropic's prompt caching requires manual cache control wrappers on client side.

**Solution**: Automatic cache point insertion for Claude 4.x and 5.x models.

```mermaid
sequenceDiagram
    participant Client
    participant LLM
    participant Processing
    participant API

    Client->>LLM: GenerateContent(messages)
    LLM->>LLM: supportsCaching(modelID)?
    alt Claude 4.x model
        LLM->>Processing: processMessagesWithCaching(autoCaching=true)
        Processing->>Processing: applyAutomaticCaching()
        Note over Processing: Add cache control to<br/>last assistant/tool message
    else Other model
        LLM->>Processing: processMessagesWithCaching(autoCaching=false)
    end
    Processing->>API: Send with cache points
    API-->>LLM: Response with cache metrics
```

**Implementation**:
- `supportsCaching()`: Claude 4 and later, by the version the model ID names
- `applyAutomaticCaching()`: Adds `CacheControl{Type: "ephemeral", TTL: "5m"}` to last cacheable message (assistant or tool response)
- **Why last message?** Caches conversation history before new user input
- **TTL Options**: 5 minutes (default) or 1 hour through `EphemeralCacheOneHour()`. The models AWS documents with the 5-minute TTL only, Claude before 4.5 and Nova, get their cache points without a TTL, which AWS reads as 5 minutes, and a 1-hour request on them is reported in `Warnings`; every other model gets the TTL as asked

**Benefits**:
- 90% cost reduction on cached tokens  
- Zero client code changes with automatic caching
- Works with both Legacy and Converse APIs
- Supports both manual (`WithCacheControl()`) and automatic (`WithAutomaticCaching()`) modes

## Tool Calling Implementation

### Provider-Specific Differences

**Why different implementations?**

Different providers use different formats for tool inputs in Converse API:

| Provider | Input Format | Handled By |
|----------|-------------|------------|
| Anthropic | Native JSON objects | `map[string]any` direct |
| Nova | Native JSON objects | `map[string]any` direct |
| Qwen / Mistral / MiniMax / Nemotron | Native JSON objects | `map[string]any` direct |
| GLM (Z.AI) | Native JSON objects | `map[string]any` direct |

**Problems with specific models**:
- **Meta Llama 3.3/3.1 70B/8B**: Unstable behavior when processing tool call results.
- **Mistral Magistral Small**: Tool calls through Converse on the bedrock-runtime endpoint failed in our tests; AWS lists client-side tool calling on the bedrock-mantle endpoint.
- **Moonshot Kimi K2-Thinking**: Unstable tool calling behavior in streaming mode.
- **Qwen3-VL**: Unstable tool calling in streaming mode.

**Solution**: Models with backend issues or instability are excluded from tool calling tests.

### Tool schemas on Converse

The AWS SDK writes a tool's `inputSchema` through its own document encoder, which writes a `json.Number` as a string and a byte slice (`json.RawMessage` included) as an array of bytes. A schema that is neither plain Go values nor a struct tagged for documents is therefore turned into plain values through `encoding/json` with exact numbers before it goes out, so `"maxItems": 5` stays a number and a raw schema stays an object; a struct tagged for documents goes as it is and keeps its field order.

### Document Marshal for Tool Responses

**Why `MarshalSmithyDocument()`?**

When extracting tool call from response, `block.Value.Input` is a `document.Interface`, not a plain Go type, and `json.Marshal` on it returns `{}`:

```go
// WRONG: json.Marshal on the document returns {}
argsJSON, _ := json.Marshal(block.Value.Input)  

// CORRECT: Use MarshalSmithyDocument to get JSON bytes directly
argsJSON, err := block.Value.Input.MarshalSmithyDocument()
if err != nil {
    return fmt.Errorf("failed to marshal tool input: %w", err)
}
// argsJSON is now []byte with the JSON representation
```

## Reasoning (Thinking) Support

### Models Supporting Reasoning

A reasoning request only reaches the wire for families that have a thinking configuration on this platform. The rest carry nothing.

**Converse API** — a thinking configuration is sent for:
- Claude: every release `ClaudeReasoningKindFor` knows (`llms/reasoning/claude_capability.go`), Fable and Mythos included — `thinking` in `additionalModelRequestFields`, adaptive or budget (see below)
- Amazon Nova 2 Lite — `reasoningConfig` in `additionalModelRequestFields`. Nova 2 Pro, Micro and Sonic do not get it
- xAI Grok 4.x — `reasoning.effort` in `additionalModelRequestFields`
- OpenAI GPT OSS 120B and 20B — `reasoning_effort` in `additionalModelRequestFields`
- Z.AI GLM 5.3 and 5.4 — `reasoning_effort` in `additionalModelRequestFields`

**Legacy API** (InvokeModel) — a thinking configuration is sent for:
- Claude: the same releases — `thinking` in the Anthropic body
- Amazon Nova 2 Lite — `reasoningConfig` inside `inferenceConfig`

**Models that take no reasoning configuration here**: Moonshot Kimi K2-Thinking, MiniMax M2/M2.1/M2.5, DeepSeek R1, NVIDIA Nemotron 3 Super, Qwen3 32B, Magistral Small. AWS documents no reasoning field for them, so a `WithReasoning` call on them changes nothing on the wire. Neither does it on Amazon Ergo-1.0, which reasons at one fixed depth, nor on Kimi K3 and K3.1, whose cards ask for the effort through any API but Converse; `Warnings` reports the level as dropped.

**Z-AI GLM 4.7/4.7 Flash/5** are not reasoning models here: their AWS model cards document neither reasoning nor a field that controls it, `ReasoningSupportFor` reports them as not reasoning, and a `WithReasoning` call on them changes nothing on the wire.

**How the wire shape is resolved**

Claude thinking is not a single flag — the generation resolves adaptive vs. budget thinking from the model via the shared `llms/reasoning` capability tables (the same source of truth used by the first-party Anthropic provider):

- **Adaptive-only** (Opus 4.7 and later, Sonnet 5 and later, Haiku 5.5, Fable 5 and later, Mythos 5 and later): `thinking.type=adaptive` + `output_config.effort` when the call names an effort (without one the model's own default applies); budget thinking and sampling params are rejected. Every Claude from 4.7 on, Fable and Mythos included, takes `low` to `max`; Opus 4.6 and Sonnet 4.6 take `max` but not `xhigh`, which goes out as `high` with a warning. Every Claude from 5 on thinks by default (Opus 5 is a breaking change from Opus 4.8, which defaults off). `WithReasoningDisabled()` sends `thinking.type=disabled` to Opus 5, Sonnet 5 and Haiku 5.5 and no effort beside it; Sonnet 5.5, which rejects `disabled`, gets its lowest level `thinking.type=between_tools` with no effort and a `WarningSubstitute`; the others from 5 on (Opus 5.5 and 5.6, Sonnet 5.6, Fable, Mythos) cannot be disabled and return `ErrReasoningOffUnsupported`. Opus 4.7/4.8 default off, so omitting thinking already yields off.
- **Adaptive + budget** (Opus 4.6, Sonnet 4.6): either mechanism; caller preference honored.
- **Budget-only** (Opus 4.5, Sonnet 4.5, Haiku 4.5): `thinking.type=enabled` + `budget_tokens`. Opus 4.6 and Sonnet 4.6 also carry `output_config.effort` on this path; on Bedrock, effort on Opus 4.5 is a beta behind the `effort-2025-11-24` beta header, which this door does not send, so it leaves the effort off.

Nova 2 carries `type` plus `maxReasoningEffort` (low/medium/high) on both paths, and its top effort clears `maxTokens`, `temperature`, `topP` and `topK`, which Nova refuses beside it. Nova refuses `type` without an effort, so `WithAdaptiveReasoning` with no effort goes out as `medium` and is reported in `Warnings`. On every Nova model both paths keep `temperature` and `topP` within 0.00001–1, `topK` within 0–128 and the answer limit within the documented maximum, and report a clamped value in `Warnings`. Grok carries an effort and nothing else. GPT OSS carries only `reasoning_effort`: `low`, `medium` or `high`; `minimal` rises to `low`, `xhigh` and `max` fall to `high`. GLM takes the same field: 5.3 from `low` to `max`, 5.4 `low`, `high` and `max`, with `medium` lowered to `low` and `xhigh` to `high`. `WithReasoningDisabled()` sends `reasoning.effort: "none"` to GPT-6 Sol, GPT-6 Luna and Grok 4.3, whose model cards list that level, and returns a typed `ErrReasoningOffUnsupported` for a listed model whose thinking can be neither turned off nor lowered, such as Fable, Mythos, any other GPT from 5.5 on, GPT OSS, DeepSeek R1, GLM 5.3 and 5.4 or Amazon Ergo-1.0. A version the tables do not list that only inherits that refusal goes out instead, with the disable of the newest release of its line that documents one (`thinking.type=disabled` for `anthropic.claude-opus-6-v1:0`, `reasoning.effort: "none"` for `xai.grok-4.8` on Converse) or with no disable when none does (an unlisted Fable or Mythos such as `anthropic.claude-fable-6-v1:0`), and `Warnings` carries a `WarningInherit` naming what was sent.

## Structured Output

The provider-neutral `llms.WithStructuredOutput` is supported on both API paths for the Claude models Bedrock serves it for — Opus, Sonnet and Haiku from 4.5, Fable, Mythos 5.1 and 5.2; any other listed Claude model returns a typed `ErrStructuredOutputUnsupported` before the request. On the Converse API the other families get it only where their AWS model card lists structured outputs — among them DeepSeek V3.1 and V3.2, GPT OSS, Qwen3, Mistral Large 3, GLM, Kimi, MiniMax, Nemotron and Amazon Ergo-1.0. Nova, Llama and every model whose card is silent return the same typed error. A version the tables do not list yet follows the newest listed release below it in its line: where only that release would refuse the schema, the schema still goes out and `ContentResponse.Warnings` carries a `WarningInherit` naming what was sent. That holds on both paths for an unlisted Claude version such as `anthropic.claude-opus-6-0-v1:0`, and on Converse for an unlisted GPT, GLM, Kimi, MiniMax or Gemma version, such as `minimax.minimax-m3.5`; Bedrock's DeepSeek, Mistral and size-suffixed Qwen ids follow no listed release, so an unlisted one still gets the typed error, and the legacy path still refuses every non-Anthropic model. The final response is guaranteed to be a single JSON value matching the supplied JSON Schema (Draft 2020-12), validated locally against the original schema.

```go
schema := json.RawMessage(`{
    "type": "object",
    "properties": {"country": {"type": "string"}, "capital": {"type": "string"}},
    "required": ["country", "capital"],
    "additionalProperties": false
}`)

resp, err := llm.GenerateContent(ctx, messages,
    llms.WithStructuredOutput(llms.StructuredOutputConfig{Name: "capital", Schema: schema}))
```

**Wire mapping**:
- **Converse**: native `OutputConfig.TextFormat` with a `JsonSchemaDefinition` (AWS SDK types). Rides both `Converse` and `ConverseStream`. GPT-5.6 and every GPT-6.x get `additionalModelRequestFields.text.format.strict`, which their model cards ask for (`reasoning.BedrockStructuredOutputNeedsStrict`). Of them only GPT-6.1 Sol, GPT-6.2 Sol and a later Sol that follows them take a schema on `ConverseStream`; the cards of the others, Terra, Luna and Astra included, document it on non-streaming calls only, so the door refuses a streamed schema for them with the typed error (`reasoning.BedrockSchemaOnNonStreamingOnly`).
- **Legacy (InvokeModel)**: Anthropic-compatible `output_config.format`, merged with reasoning `output_config.effort` when both are set.

**Requirements and behavior**:
- Every object node must set `additionalProperties: false`: the door refuses a schema that omits it with a typed `ErrStructuredOutputConfig` before the request is sent. AWS documents `additionalProperties` set to anything other than `false` as unsupported.
- AWS takes at most 12 optional properties and 16 union-typed ones (a type array or `anyOf`) in a schema, nested objects included: the door refuses a larger schema with the same `ErrStructuredOutputConfig`, naming the count and the limit, before the request is sent. Claude 5.6 and later take any number of both.
- Only Anthropic models are supported on the legacy path; a non-Anthropic legacy model returns a typed unsupported-path error. Converse is not restricted to Claude — a model whose AWS model card lists Structured Outputs gets it; any other listed model returns the typed unsupported error, and an unlisted Claude, GPT, GLM, Kimi, MiniMax or Gemma version that only inherits the refusal is sent the schema with a `WarningInherit`.
- Only the final normal turn (`end_turn`/`stop_sequence`) is validated; a `tool_use`/`max_tokens`/guardrail/filtered turn is not treated as final JSON. A turn that ends with `malformed_model_output` or `schema_enforcement_failed` returns `ErrStructuredOutputValidation`, like an answer that fails the schema. On Converse the answer of Claude 5.6 and later is its last text block.
- A refusal of a Claude model (`content_filtered` on Converse, `refusal` on the legacy path) returns `llms.ErrModelRefusal` beside the response, with or without a schema.
- The response `StopReason` is surfaced on `ContentChoice.StopReason` (Converse now transfers it from the response/`MessageStopEvent`).

**Why these models?**

Extended thinking/reasoning capabilities are model-specific features. OpenAI GPT OSS models take a reasoning effort through the Converse API, while Anthropic models take thinking on both APIs.

### Message Structure with Reasoning

```mermaid
flowchart TB
    A[AI Message with Reasoning] --> B{Legacy or Converse?}
    B -->|Legacy API| C[thinking and redacted_thinking blocks]
    B -->|Converse API| D[reasoningContent blocks]
    C --> E[anthropicTextGenerationInputContent array]
    D --> F[types.ContentBlock array]
```

**Why order matters?**

A response can carry several reasoning blocks, each signed on its own, with encrypted blocks among them, and the vendor wants the blocks of the last assistant turn back unchanged and in its order. Converse puts every block back after the texts and tool calls that came before it in the response, so a progress update written after a text goes back after that text. The legacy path places blocks by tool calls only: the blocks that came before any tool call open the turn, and a block that followed a tool call follows that call again.

### Signature Preservation

Every block keeps its own signature. `reasoning.ContentReasoning` carries the blocks in `Blocks`, in the vendor's order; a reasoning made of a single unencrypted block that came before any tool call (on Converse, also before any text) keeps the classic `Content` and `Signature` fields instead. `Sequence()` reads both shapes. `Content` joins the readable text of every block for display and is not what travels back when `Blocks` is set, so hand the reasoning back as it came:

```go
// Receive: every block with its signature and place
for _, block := range choice.Reasoning.Sequence() {
    _ = block.Signature
}

// Send back
llms.TextPartWithReasoning(choice.Content, choice.Reasoning)
```

## Message Processing Pipeline

```mermaid
flowchart LR
    A[llms.MessageContent] --> B[processMessagesWithCaching]
    B --> C{autoCaching?}
    C -->|true| D[applyAutomaticCaching]
    C -->|false| E[bedrockclient.Message array]
    D --> E
    E --> F{API Type}
    F -->|Legacy| G[Provider-specific format]
    F -->|Converse| H[types.Message]
    G --> I[InvokeModel]
    H --> J[Converse]
```

### Key Transformations

**llms.MessageContent → bedrockclient.Message**:
- Role mapping (System/Human/AI/Tool → provider format)
- Content type detection (Text/Binary/ToolCall/ToolResponse)
- Reasoning extraction and formatting
- Cache control attachment

**bedrockclient.Message → AWS Request**:
- Legacy: JSON serialization with provider schemas
- Converse: AWS SDK types with document encoding

## Adding New Models

A new model goes through the Converse API, which needs no code per provider: `bedrock.WithConverseAPI()` sends whatever model ID `bedrock.WithModel` names. Adding a model means teaching the tables of `llms/reasoning` what its AWS model card documents, so that the door sends the fields the model takes and reports the ones it does not. The Legacy API needs a provider for each family (`internal/bedrockclient/provider_*.go`), and new models do not get one. The rules behind these steps are in [AGENTS.md](../../AGENTS.md), under "Changing model capabilities".

### Step-by-Step Process

1. **Read the AWS Model Card**: the reasoning field and its levels, structured outputs, tools on a stream, sampling, prompt caching. A rule the card does not state does not go into a table

2. **List the Release** (`llms/reasoning/lines.go`) if its family has a line there, before a table row names it: until then the tables read the new version as the older release it follows. The test prints a row for every answer that changes with the listing: either the model card says so, or a table still has to learn the release. `-update-line-changes` records the rows
```bash
go test ./llms/reasoning -run TestAListedReleaseDiffers
```

3. **Add a Contract Row** (`testing/vendorcontracts/testdata/contracts.tsv`): door `bedrock`, host `bedrock-runtime.us-east-1.amazonaws.com`, api `converse`, and the model card in `source`

4. **Change the Capability Tables** (`llms/reasoning`) until the row passes: `bedrock_capability.go` holds what Bedrock decides for itself (structured outputs, effort levels, tools without a stream), `claude_capability.go` the rules of Claude, `off.go` the other families whose thinking cannot be switched off. A family with a thinking field of its own also needs its mechanism in `mechanism.go` and the field in `buildConverseInput` (`internal/bedrockclient/bedrockclient_converse.go`)
```bash
go test ./testing/vendorcontracts
```

5. **Add Tests** on the request body for what a row cannot say, as `converse_model_cards_test.go` does

6. **Record HTTP Interactions**: add the model to the lists of the Converse tests in `bedrockllm_test.go` (`TestAmazonOutputConverseAPI`, `TestAmazonStreamingOutputConverseAPI`, `TestAmazonToolCallingConverseAPI`, `TestAmazonReasoningConverseAPI`). Recording a test calls every model on its list again
```bash
HTTPRR_RECORD=. go test -v -run TestAmazonOutputConverseAPI ./llms/bedrock
```

7. **Add a Model Constant** (`models_list.go`) if the ID deserves a name; no rule reads that file

## Testing Strategy

### Why httprr?

**Problem**: Integration tests require AWS credentials and cost money.

**Solution**: Record HTTP interactions once, replay for fast tests.

```bash
# Record new interactions
HTTPRR_RECORD=. go test -v -run TestName

# Debug during recording
HTTPRR_RECORD=. HTTPRR_DEBUG=true go test -v -run TestName

# Replay (default)
go test -v -run TestName
```

### Test Organization

**Test File**:

1. **bedrockllm_test.go**: Integration tests (replay needs no credentials; recording needs AWS credentials)
   - Model output validation (Converse and Legacy API)
   - Streaming behavior (Converse and Legacy API)
   - Tool calling workflows (Converse and Legacy API, with streaming variants)
   - Reasoning roundtrips (Converse and Legacy API, with streaming variants)
   - Caching metrics (automatic and manual caching)
   - Extended thinking with tool calls
   - Multi-turn caching with tools
   - Client creation with different credential types (long-lived, bearer token)

2. **bedrockllm_unit_test.go**: Unit tests (no credentials)
   - Message processing logic
   - Option configuration
   - Cache control application
   - Provider detection

**Why separate files?**

- Unit tests run in CI without credentials
- Integration tests record once, replay forever
- Tool tests validate complex workflows

## Error Handling

### Error Mapping Strategy

**Why custom mapping?**

AWS errors are provider-specific strings. The door returns them as the AWS SDK does; `MapError` (`errors.go`) turns the common errors AWS documents into standardized codes for client logic, and returns an error that already carries an `llms` code, such as `ErrCodeTruncated`, unchanged.

**Usage**:
```go
var llmErr *llms.Error
if errors.As(bedrock.MapError(err), &llmErr) {
    switch llmErr.Code {
    case llms.ErrCodeRateLimit:
        // Implement backoff
    }
}
```

## Streaming Implementation

### Event Processing Pattern

**Both APIs use AWS SDK event streams**, but different event types:

**Legacy API**:
```go
// Anthropic: streamingCompletionResponseChunk
types: message_start, content_block_delta, message_delta, message_stop
```

**Converse API**:
```go
// AWS SDK types
ConverseStreamOutputMemberContentBlockDelta
ConverseStreamOutputMemberContentBlockStart
ConverseStreamOutputMemberContentBlockStop
```

### Tool Call Streaming Accumulation

**Why accumulation needed?**

Tool arguments arrive in chunks:

```go
// Chunk 1: {"operation"
// Chunk 2: :"multiply","a"
// Chunk 3: :15,"b":8}
```

**Solution**: Accumulate in `streaming.ToolCall` map, send complete call at `ContentBlockStop`.

## Maintenance Guidelines

### When to Use Legacy vs Converse API

**Use Legacy API**:
- Need Anthropic-specific cache_control format
- Debugging provider-specific issues
- Note that this path implements seven provider families only; Converse serves every
  model in `models_list.go`

**Use Converse API**:
- Default for new implementations
- Better error messages
- Unified tool calling
- Native cachePoint support

### Adding Caching Support

**Criteria**:
1. A Claude 4 or later needs nothing: `supportsCaching()` in `bedrockllm.go` reads its version
2. A model of another family gets its own case there
3. Check the model's minimum prefix per cache checkpoint on its AWS model card (512, 1,024 or 4,096 tokens depending on the model)
4. Add tests in `TestAmazonAutomaticCachingConverseAPI` and `TestAmazonAutomaticCachingLegacyAPI`

### Common Pitfalls

**1. Forgetting to handle nil FunctionCall**
```go
// BAD
Name: part.FunctionCall.Name  // Panic if nil

// GOOD
if part.FunctionCall == nil {
    return errors.New("missing function call")
}
```

**2. Ignoring marshal errors**
```go
// BAD
argsJSON, _ := json.Marshal(data)

// GOOD
argsJSON, err := json.Marshal(data)
if err != nil {
    return fmt.Errorf("marshal failed: %w", err)
}
```

**3. Not checking tool call arguments validity**
```go
// BAD - may pass invalid JSON to tool
toolCall.FunctionCall.Arguments  // No validation

// GOOD - validate tool arguments can be parsed
var args map[string]any
if err := json.Unmarshal([]byte(toolCall.FunctionCall.Arguments), &args); err != nil {
    return fmt.Errorf("invalid tool arguments: %w", err)
}
```

## File Organization

```
llms/bedrock/
├── bedrockllm.go              # Main LLM implementation, message processing, caching
├── bedrockllm_option.go       # Configuration options
├── bedrockllm_test.go         # Integration tests (httprr recorded)
├── bedrockllm_unit_test.go    # Unit tests (no AWS required)
├── models_list.go             # Model constants and documentation
├── errors.go                  # Error mapping
├── doc.go                     # Package documentation
├── tool_call_test.go          # Tool call processing tests
├── llmtest_test.go            # LLM interface compliance tests
└── internal/bedrockclient/
    ├── bedrockclient.go           # Legacy API client
    ├── bedrockclient_converse.go  # Converse API client
    ├── bedrockclient_util.go      # Smithy validation
    ├── bedrockclient_test.go      # Client tests
    ├── bedrockclient_integration_test.go  # Client construction test
    ├── provider_anthropic.go      # Anthropic-specific implementation
    ├── provider_nova.go           # Nova-specific implementation
    ├── provider_*.go              # Other providers
    └── *_test.go                  # Provider tests
```

## Key Design Decisions

### Why Separate Provider Files?

**Problem**: Single file would be 5000+ lines with mixed concerns.

**Solution**: Each provider in separate file with consistent interface.

**Benefits**:
- Easy to add new providers
- Clear separation of model-specific logic
- Isolated testing

### Why Two Cache Control Formats?

**Legacy API**: Anthropic's `cache_control` in message content
```json
{
  "type": "text",
  "text": "...",
  "cache_control": {"type": "ephemeral", "ttl": "5m"}
}
```

**Converse API**: AWS's `cachePoint` blocks
```json
{
  "content": [
    {"text": "..."},
    {"cachePoint": {"type": "default", "ttl": "5m"}}
  ]
}
```

**Why support both?**
- Legacy API: Anthropic `cache_control` format required (embedded in content blocks)
- Converse API: AWS `cachePoint` format required (separate content block type)
- Automatic caching abstracts the difference by using appropriate format based on API

### Message Processing: Content Parts to Messages

**Key Insight**: `llms.MessageContent` supports multiple content parts (text, images, tool calls), but provider APIs may require them as separate messages or flattened arrays.

**Processing Flow**:
```go
// Input: Single MessageContent with multiple parts
llms.MessageContent{
    Role: llms.ChatMessageTypeHuman,
    Parts: [TextPart("Describe"), BinaryPart(imageData)]
}

// Output: Flat message array for provider API
[
    Message{Type: "text", Content: "Describe"},
    Message{Type: "image", Content: string(rawImageBytes), MimeType: "image/jpeg"}
]
```

**Why flatten?**
- Anthropic Legacy API: Requires flat content array per message
- Nova/other providers: Each content type is separate array element
- Simplifies provider-specific serialization logic

## Debugging Guide

### Enable HTTP Logging

```bash
HTTPRR_HTTPDEBUG=true go test -v -run TestName
```

### Check Cache Metrics

```go
resp.Choices[0].GenerationInfo["CacheReadInputTokens"]      // Tokens read from cache
resp.Choices[0].GenerationInfo["CacheCreationInputTokens"]  // Tokens written to cache
```

### Validate Tool Call Arguments

Look for empty `Arguments` in logs - indicates parsing issue:
```go
if len(arguments) == 0 {
    // Check FunctionCall.Arguments JSON validity
}
```

### Common Errors

**"unsupported message type"**
- Added new ContentPart type without handling in processMessages()

**"role not supported"**
- Provider doesn't support message role (e.g., Function role)

**A `max_tokens` stop**
- The response comes back truncated (`Truncated=true`), or as `ErrCodeTruncated` with `llms.WithFailOnTruncation()`

**"cached HTTP response not found"**
- httprr recording changed, re-record with `HTTPRR_RECORD=.`

## Performance Considerations

### Automatic Caching Impact

**First request**: writes the cache; AWS can bill cache-write tokens above the standard input rate
**Subsequent requests**: cached tokens are read at a lower rate

**Best for**:
- Long conversations (3+ turns)
- Large system prompts (above the model's minimum checkpoint size)
- Repeated context (tools, RAG documents)

### Streaming Latency

**Use streaming when**:
- User-facing chat interfaces
- Long responses (>500 tokens)
- Real-time feedback needed

## Future Enhancements

### Potential Improvements

1. **Converse API Migration**
   - Move all models to Converse API
   - Deprecate Legacy API providers
   - Why: Simpler maintenance, better consistency

2. **Smart Cache TTL Selection**
   - 5m for short conversations
   - 1h for long sessions
   - Why: Optimize cost vs cache hit rate

3. **Structured Output for non-Anthropic legacy models**
   - The legacy InvokeModel structured-output path is Anthropic-only; other
     providers currently return a typed unsupported-path error (use Converse)
   - Why: each legacy provider needs its own request shape

_(Schema-constrained structured output itself is already implemented — see the
[Structured Output](#structured-output) section.)_

## Contributing

### Before Adding Features

1. Check if Converse API supports it natively
2. Consider impact on both API paths
3. Add tests for both streaming and non-streaming
4. Update httprr recordings

### Code Review Checklist

- [ ] Error handling for all AWS SDK calls
- [ ] Nil checks for optional fields
- [ ] Cache control doesn't break non-caching models
- [ ] Tool calling tested with real model
- [ ] httprr recordings committed
- [ ] Documentation updated

## Supported Model Matrix

Automatic caching applies to Claude models. On Converse `WithCacheControl` sends a cache point for any model, and AWS lists explicit caching for Nova as well; on InvokeModel only the Claude body carries a cache point, and the system prompt goes uncached there.

| Provider | Tool Calling | Reasoning | Streaming | Multimodal | Caching | Structured Output |
|----------|-------------|-----------|-----------|------------|---------|-------------------|
| Claude Fable 5/5.1/5.2 | ✅ | ✅ (always-on) | ✅ | ✅ | ✅ | ✅ |
| Claude Opus 5/4.8/4.7 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Claude Opus 4.6/4.5 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Claude Sonnet 5 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Claude Sonnet 4.6/4.5 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Claude Haiku 4.5 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ (not through `in.`) |
| Nova 2 Lite | ✅ | ✅ | ✅ | ✅ | Manual (Converse) | ❌ |
| Nova Pro/Lite/Micro | ✅ | ❌ | ✅ | Pro/Lite only | Manual (Converse) | ❌ |
| Amazon Ergo-1.0 | ✅ | ✅ (always-on, one depth) | ✅ | ❌ | ❌ | Converse native* |
| Llama 4 / 3.x | Limited | ❌ | ✅ | Some (Llama 4) | ❌ | ❌ |
| DeepSeek V3.2 | ✅ | ❌ | ✅ | ❌ | ❌ | Converse native* |
| DeepSeek R1 | ❌ | ✅ (always-on) | ✅ | ❌ | ❌ | ❌ |
| OpenAI GPT (OSS) | ✅ | ✅ | ✅ | ❌ | ❌ | Converse native* |
| Qwen3 | Varies** | Some (32B, Next 80B, 235B 2507; no config sent) | ✅ | Some | ❌ | Converse native* |
| Mistral | ✅*** | Some (Magistral Small; no config sent) | ✅ | Some | ❌ | Converse native* |
| Moonshot Kimi | ✅**** | ✅ | ✅ | Some | ❌ | Converse native* |
| MiniMax M2/M2.1/M2.5 | ✅ | Not documented by AWS | ✅ | ❌ | ❌ | Converse native* |
| GLM-4.7/4.7-Flash/5 | ✅ | ❌ | ✅ | ❌ | ❌ | Converse native* |
| GLM-5.3/5.4 | ✅ | ✅ (always-on) | ✅ | 5.4 only | ❌ | Converse native* |
| NVIDIA Nemotron 3 Super | ✅ | Not documented by AWS***** | ✅ | ❌ | ❌ | Converse native* |

*Converse native: structured output is passed via AWS `OutputConfig.TextFormat`; only for the models whose AWS model card lists Structured Outputs. The legacy InvokeModel structured-output path is implemented for Anthropic only.  
**Qwen3: Most models support tools, except Qwen3-VL (unstable in streaming)  
***Mistral: Large 3 and Large 2402 support tools; tool calls through Converse on the bedrock-runtime endpoint failed in our tests for Magistral Small 2509, whose AWS card lists client-side tool calling on the bedrock-mantle endpoint  
****Moonshot: K2.5 supports tools, K2-Thinking is unstable in streaming  
*****Nemotron 3 Super: this door sends it no thinking instruction: it belongs to no family that has one on Bedrock, so `ResolveMechanism` returns none and a reasoning request on it is a no-op here.

`models_list.go` names some of these models as constants, with notes on each; `bedrock.WithModel` takes any other Bedrock model ID as a string.
