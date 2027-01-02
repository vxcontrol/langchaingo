package anthropic

import (
	"slices"
	"time"

	"github.com/vxcontrol/langchaingo/llms"
)

// WithPromptCaching enables Anthropic's prompt caching feature.
// This allows frequently-used prompts and system messages to be cached for improved
// performance and reduced costs.
//
// Usage:
//
//	llm.GenerateContent(ctx, messages,
//	    anthropic.WithPromptCaching(),
//	)
func WithPromptCaching() llms.CallOption {
	return func(opts *llms.CallOptions) {
		if opts.Metadata == nil {
			opts.Metadata = make(map[string]any)
		}
		present, _ := opts.Metadata["anthropic:beta_headers"].([]string)
		opts.Metadata["anthropic:beta_headers"] = append([]string{"prompt-caching-2024-07-31"}, present...)
	}
}

// WithExtendedOutput enables 128K token output for Claude 3.7+.
// Standard models are limited to 8K tokens, but this beta feature allows
// generating much longer responses.
//
// Usage:
//
//	llm.GenerateContent(ctx, messages,
//	    llms.WithMaxTokens(50000),
//	    anthropic.WithExtendedOutput(),
//	)
func WithExtendedOutput() llms.CallOption {
	return func(opts *llms.CallOptions) {
		addBetaHeader(opts, "output-128k-2025-02-19")
	}
}

func addBetaHeader(opts *llms.CallOptions, header string) {
	if opts.Metadata == nil {
		opts.Metadata = make(map[string]any)
	}
	present, _ := opts.Metadata["anthropic:beta_headers"].([]string)
	opts.Metadata["anthropic:beta_headers"] = append(slices.Clone(present), header)
}

// WithInterleavedThinking enables thinking between tool calls for Claude 3.7+.
// This allows the model to use reasoning tokens to plan tool usage and interpret results.
//
// Usage:
//
//	llm.GenerateContent(ctx, messages,
//	    llms.WithTools(tools),
//	    llms.WithReasoning(llms.ReasoningMedium, 0),
//	    anthropic.WithInterleavedThinking(),
//	)
func WithInterleavedThinking() llms.CallOption {
	return func(opts *llms.CallOptions) {
		addBetaHeader(opts, anthropicInterleavedThinkingBeta)
	}
}

// WithBetaHeader adds a custom beta header for accessing Anthropic's experimental features.
// This is useful for testing new features before dedicated support is added.
//
// Usage:
//
//	llm.GenerateContent(ctx, messages,
//	    anthropic.WithBetaHeader("new-feature-2025-01-01"),
//	)
func WithBetaHeader(header string) llms.CallOption {
	return func(opts *llms.CallOptions) {
		addBetaHeader(opts, header)
	}
}

// EphemeralCache creates a standard ephemeral cache control for Anthropic with 5-minute duration.
func EphemeralCache() *llms.CacheControl {
	return &llms.CacheControl{
		Type:     "ephemeral",
		Duration: 5 * time.Minute,
	}
}

// EphemeralCacheOneHour creates a 1-hour ephemeral cache control for Anthropic.
func EphemeralCacheOneHour() *llms.CacheControl {
	return &llms.CacheControl{
		Type:     "ephemeral",
		Duration: time.Hour,
	}
}

// CachedContent represents content with caching instructions for Anthropic.
// This wraps any ContentPart and adds cache control metadata.
type CachedContent = llms.CachedContent

// WithCacheControl wraps content with cache control instructions for Anthropic.
// This allows explicit control over what content should be cached.
//
// Usage:
//
//	anthropic.WithCacheControl(
//	    llms.TextPart("long context..."),
//	    anthropic.EphemeralCache(),
//	)
func WithCacheControl(content llms.ContentPart, control *llms.CacheControl) CachedContent {
	return CachedContent{
		ContentPart:  content,
		CacheControl: control,
	}
}

// CacheStrategy defines where to apply automatic caching.
type CacheStrategy struct {
	// CacheTools enables caching for tool definitions (placed after last tool).
	CacheTools bool
	// CacheSystem enables caching for system messages (placed after system content).
	CacheSystem bool
	// CacheMessages enables caching for conversation history (placed after last message).
	CacheMessages bool
	// TTL specifies cache duration ("5m" or "1h"). Defaults to "5m" if empty.
	TTL string
}

// WithCacheStrategy enables automatic cache control placement based on strategy.
// This option applies to a single GenerateContent/Call invocation and replaces
// the client's default strategy for it: an empty strategy places no markers.
//
// Example for AI agent with many tools:
//
//	llm.GenerateContent(ctx, messages,
//	    anthropic.WithCacheStrategy(anthropic.CacheStrategy{
//	        CacheTools: true,  // Cache tool definitions
//	        CacheSystem: true, // Cache system prompt
//	    }),
//	)
func WithCacheStrategy(strategy CacheStrategy) llms.CallOption {
	return func(opts *llms.CallOptions) {
		if opts.Metadata == nil {
			opts.Metadata = make(map[string]any)
		}
		opts.Metadata["anthropic:cache_strategy"] = strategy
	}
}
