package reasoning

import (
	"bytes"
	"encoding/json"
	"fmt"
	"regexp"
	"strings"
	"sync"
)

const trimCharset = "\t\r\n "

var (
	reMatchReasoningContent = regexp.MustCompile(`(?s)^(.*?)<(think|thinking)>(.*?)</(?:think|thinking)>\s*(.*?)$`)
	reMatchCutReasoning     = regexp.MustCompile(`(?s)^\s*<(?:think|thinking)>(.*)$`)
)

type ContentReasoning struct {
	// Content is the reasoning content of the assistant message before the final answer.
	Content string `json:"content,omitempty"`

	// Signature is the signature of the reasoning contents.
	Signature []byte `json:"signature,omitempty"`

	// Blocks, when set, is what travels back to the vendor; Content then only
	// mirrors their text.
	Blocks []Block `json:"blocks,omitempty"`

	// Model is the model that wrote the reasoning, as the door that read the
	// answer named it; empty when unknown.
	Model string `json:"model,omitempty"`
}

func (r *ContentReasoning) WrittenBy(model string) *ContentReasoning {
	if r != nil {
		r.Model = model
	}
	return r
}

// IsEmpty reports whether there is nothing to carry back into the next turn.
func (r *ContentReasoning) IsEmpty() bool {
	return r == nil || (r.Content == "" && len(r.Signature) == 0 && len(r.Blocks) == 0)
}

// HasContent reports whether the model actually reasoned.
func (r *ContentReasoning) HasContent() bool {
	return r != nil && r.Content != ""
}

func (r *ContentReasoning) String() string {
	if r.IsEmpty() {
		return "Reasoning: (empty)"
	}

	var buf bytes.Buffer
	buf.WriteString("Reasoning: ")
	buf.WriteString(r.Content)
	if len(r.Signature) > 0 {
		buf.WriteString("\nSignature: ")
		buf.Write(r.Signature)
	}
	if len(r.Blocks) > 0 {
		encrypted, size := 0, 0
		for _, block := range r.Blocks {
			if block.Redacted != nil {
				encrypted++
				size += len(block.Redacted)
			}
		}
		fmt.Fprintf(&buf, "\nBlocks: %d, %d encrypted (%d bytes)", len(r.Blocks), encrypted, size)
	}

	return buf.String()
}

func (r *ContentReasoning) MarshalJSON() ([]byte, error) {
	type Alias ContentReasoning
	return json.Marshal(&struct {
		*Alias
	}{
		Alias: (*Alias)(r),
	})
}

func (r *ContentReasoning) UnmarshalJSON(data []byte) error {
	type Alias ContentReasoning
	aux := &struct {
		*Alias
		Redacted        json.RawMessage `json:"redacted,omitempty"`
		RedactedContent json.RawMessage `json:"redacted_content,omitempty"`
	}{
		Alias: (*Alias)(r),
	}
	if err := json.Unmarshal(data, aux); err != nil {
		return err
	}
	if err := r.readStoredRedacted(aux.Redacted); err != nil {
		return err
	}
	return r.readStoredRedacted(aux.RedactedContent)
}

func (r *ContentReasoning) readStoredRedacted(raw json.RawMessage) error {
	raw = bytes.TrimSpace(raw)
	var encrypted [][]byte
	switch {
	case len(raw) == 0 || bytes.Equal(raw, []byte("null")):
		return nil
	case raw[0] == '"':
		var block []byte
		if err := json.Unmarshal(raw, &block); err != nil {
			return err
		}
		encrypted = append(encrypted, block)
	default:
		if err := json.Unmarshal(raw, &encrypted); err != nil {
			return err
		}
	}

	blocks := r.Sequence()
	for _, data := range encrypted {
		blocks = append(blocks, Block{Redacted: data})
	}
	if stored := FromBlocks(blocks); stored != nil {
		*r = *stored.WrittenBy(r.Model)
	}
	return nil
}

type ChunkContentSplitterState int

const (
	ChunkContentSplitterStateText ChunkContentSplitterState = iota
	ChunkContentSplitterStateReasoning
)

type ChunkContentSplitter interface {
	// Split returns the text and the reasoning of chunk, holding back an end of it
	// that may begin a tag.
	Split(chunk string) (string, string)
	// Flush returns what Split held back, at the end of the stream.
	Flush() (string, string)
	// Quoted returns the text from a tag that opened after the answer had begun and
	// has not closed, and goes on as text: Split gave it out as reasoning, and at the
	// end of the reasoning it is part of the answer.
	Quoted() string
	// KeepInnerTags is for a host that sends reasoning in a field of its own: from here
	// on a tag inside the answer is text, and only one that begins it opens reasoning.
	// said is the part of the answer that did not pass through Split.
	KeepInnerTags(said string)
	GetState() ChunkContentSplitterState
}

type chunkContentSplitter struct {
	mx      sync.Mutex
	state   ChunkContentSplitterState
	held    string
	hasText bool
	quoted  strings.Builder

	keepsInnerTags bool
}

func NewChunkContentSplitter() ChunkContentSplitter {
	return &chunkContentSplitter{}
}

var reasoningTags = map[ChunkContentSplitterState][]string{
	ChunkContentSplitterStateText:      {"<think>", "<thinking>"},
	ChunkContentSplitterStateReasoning: {"</think>", "</thinking>"},
}

func (c *chunkContentSplitter) Split(chunk string) (string, string) {
	if c == nil { // splitter is not initialized and it does not work
		return "", chunk
	}

	c.mx.Lock()
	defer c.mx.Unlock()

	var read [2]strings.Builder
	rest := c.held + chunk
	for {
		at, size := firstTag(rest, reasoningTags[c.state])
		if at < 0 {
			break
		}
		read[c.state].WriteString(rest[:at])
		c.note(rest[:at])
		if c.state == ChunkContentSplitterStateText && c.hasText && c.keepsInnerTags {
			read[c.state].WriteString(rest[at : at+size])
			rest = rest[at+size:]
			continue
		}
		if c.state == ChunkContentSplitterStateText {
			c.state = ChunkContentSplitterStateReasoning
			if c.hasText {
				c.quoted.WriteString(rest[at : at+size])
			}
		} else {
			c.state = ChunkContentSplitterStateText
			c.quoted.Reset()
		}
		rest = rest[at+size:]
	}
	whole := len(rest) - begunTag(rest, reasoningTags[c.state])
	read[c.state].WriteString(rest[:whole])
	c.note(rest[:whole])
	c.held = rest[whole:]

	return read[ChunkContentSplitterStateText].String(), read[ChunkContentSplitterStateReasoning].String()
}

func (c *chunkContentSplitter) note(read string) {
	if c.state == ChunkContentSplitterStateText {
		c.hasText = c.hasText || strings.TrimSpace(read) != ""
	} else if c.quoted.Len() > 0 {
		c.quoted.WriteString(read)
	}
}

func (c *chunkContentSplitter) Quoted() string {
	if c == nil {
		return ""
	}

	c.mx.Lock()
	defer c.mx.Unlock()

	quoted := c.quoted.String()
	if quoted != "" {
		c.quoted.Reset()
		c.state = ChunkContentSplitterStateText
	}
	return quoted
}

func (c *chunkContentSplitter) KeepInnerTags(said string) {
	if c == nil {
		return
	}

	c.mx.Lock()
	defer c.mx.Unlock()

	c.keepsInnerTags = true
	c.hasText = c.hasText || strings.TrimSpace(said) != ""
}

func (c *chunkContentSplitter) Flush() (string, string) {
	if c == nil {
		return "", ""
	}

	c.mx.Lock()
	defer c.mx.Unlock()

	held := c.held
	c.note(held)
	c.held = ""
	if c.state == ChunkContentSplitterStateReasoning {
		return "", held
	}
	return held, ""
}

func firstTag(text string, tags []string) (at, size int) {
	at = -1
	for _, tag := range tags {
		if i := strings.Index(text, tag); i >= 0 && (at < 0 || i < at) {
			at, size = i, len(tag)
		}
	}
	return at, size
}

// begunTag returns the length of the end of text that a tag may go on from.
func begunTag(text string, tags []string) int {
	from := strings.LastIndexByte(text, '<')
	if from < 0 {
		return 0
	}
	for _, tag := range tags {
		if strings.HasPrefix(tag, text[from:]) {
			return len(text) - from
		}
	}
	return 0
}

func (c *chunkContentSplitter) GetState() ChunkContentSplitterState {
	if c == nil { // splitter is not initialized and returns default state
		return ChunkContentSplitterStateText
	}

	c.mx.Lock()
	defer c.mx.Unlock()

	return c.state
}

func SplitContent(content string) (string, string) {
	content = strings.Trim(content, trimCharset)

	matches := reMatchReasoningContent.FindStringSubmatch(content)
	if len(matches) < 5 {
		return "", content
	}

	prefix := strings.Trim(matches[1], trimCharset)
	reasoning := strings.Trim(matches[3], trimCharset)
	text := strings.Trim(matches[4], trimCharset)

	if prefix != "" {
		text = prefix + "\n" + text
	}

	return reasoning, text
}

func SplitCutContent(content string) (string, string) {
	reasoning, text := SplitContent(content)
	if cut := reMatchCutReasoning.FindStringSubmatch(text); reasoning == "" && cut != nil {
		return strings.Trim(cut[1], trimCharset), ""
	}
	return reasoning, text
}

func SplitContentWithReasoning(content string) (*ContentReasoning, string) {
	reasoning, text := SplitContent(content)
	return &ContentReasoning{
		Content:   reasoning,
		Signature: nil, // received in special field in the response
	}, text
}

// IsReasoningModel returns true if the model is a reasoning/thinking model.
// This includes OpenAI o1/o3/GPT-5 series, Anthropic Claude 3.7+, DeepSeek reasoner, etc.
// For runtime checking of LLM instances, use SupportsReasoningModel instead.
func IsReasoningModel(model string) bool {
	return DefaultIsReasoningModel(model)
}

// DefaultIsReasoningModel provides the default reasoning model detection logic.
// This can be used by LLM implementations that want to extend rather than replace
// the default detection logic.
func DefaultIsReasoningModel(model string) bool {
	if _, own := chatTemplateOf(model); own || DashScopeQwen4(model) || reasonsOnOpenRouter(model) {
		return true
	}
	for _, form := range modelSpellings(model) {
		if namesReasoningModel(form) {
			return true
		}
	}
	return false
}

// ServedByMistral reports whether the name is one only Mistral's endpoint uses:
// a Mistral family, or GLM spelled the way Mistral lists it (glm-5-2, zai-glm-5-2, never
// with a dot, as Cerebras does), bare or behind LiteLLM's mistral/ prefix.
func ServedByMistral(model string) bool {
	m := strings.TrimPrefix(strings.ToLower(model), "mistral/")
	if strings.ContainsAny(m, "/:") {
		return false
	}
	if strings.HasPrefix(m, "zai-glm") && !strings.Contains(m, ".") || strings.HasPrefix(m, "magistral-") ||
		mistralReasons(m) || mistralWithoutReasoning(m) {
		return true
	}
	rest, ok := strings.CutPrefix(m, "glm-")
	if !ok {
		return false
	}
	major, minor, ok := strings.Cut(rest, "-")
	return ok && isDigits(major) && isDigits(minor)
}

func isDigits(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if r < '0' || r > '9' {
			return false
		}
	}
	return true
}

func mistralWithoutReasoning(model string) bool {
	if mistralReasons(model) || strings.HasPrefix(model, "magistral") || strings.HasPrefix(model, "ministral-") && strings.Contains(model, "reasoning") {
		return false
	}
	for _, prefix := range []string{
		"mistral-", "ministral-", "codestral", "devstral", "pixtral", "voxtral", "open-mistral", "open-mixtral",
	} {
		if strings.HasPrefix(model, prefix) {
			return true
		}
	}
	return false
}

func mistralReasons(model string) bool {
	if model == "mistral-medium" {
		return true
	}
	for _, prefix := range []string{
		"mistral-medium-3", "mistral-medium-latest", "mistral-medium-2604",
		"mistral-small-2603", "mistral-small-latest", "mistral-small-4",
		"mistral-large-4", "mistral-5-",
		"mistral-vibe-cli",
	} {
		if strings.HasPrefix(model, prefix) {
			return true
		}
	}
	return false
}

func IsMistralLarge4(model string) bool {
	return namesFamily(model, "mistral-large-4")
}

func nvidiaNonChatSurface(model string) bool {
	return strings.Contains(model, "-embed-") ||
		strings.Contains(model, "-rerank-") ||
		strings.Contains(model, "-asr-") ||
		strings.Contains(model, "content-safety")
}

func namesReasoningModel(modelLower string) bool { //nolint:funlen // a flat catalog of model-family prefix checks; splitting hurts readability
	if strings.Contains(modelLower, "-chat-latest") || openAIChatVariant(modelLower) {
		return false
	}

	// OpenAI reasoning models
	if strings.HasPrefix(modelLower, "gpt-5") ||
		hasGeneration(modelLower, "gpt-6") ||
		strings.HasPrefix(modelLower, "gpt-oss") ||
		strings.HasPrefix(modelLower, "o1") ||
		strings.HasPrefix(modelLower, "o3") ||
		strings.HasPrefix(modelLower, "o4-mini") ||
		modelLower == "gpt-latest" {
		return true
	}

	// Anthropic extended thinking / adaptive models
	claudeName := canonicalClaude(modelLower)
	if strings.Contains(claudeName, "claude-3-7") ||
		strings.HasPrefix(claudeName, "claude-opus-4") ||
		strings.HasPrefix(claudeName, "claude-opus-5") ||
		strings.HasPrefix(claudeName, "claude-sonnet-4") ||
		strings.HasPrefix(claudeName, "claude-sonnet-5") ||
		strings.Contains(claudeName, "claude-fable-5") ||
		strings.Contains(claudeName, "claude-mythos-5") ||
		strings.Contains(claudeName, "claude-haiku-4-5") ||
		ClaudeSupportsThinking(claudeName) {
		return true
	}

	// DeepSeek reasoning models
	if strings.Contains(modelLower, "deepseek-r1") ||
		strings.Contains(modelLower, "deepseek-reasoner") ||
		strings.Contains(modelLower, "deepseek-chat-v3.") ||
		strings.Contains(modelLower, "deepseek-v3.1") ||
		strings.HasPrefix(modelLower, "deepseek-v3.2") ||
		strings.HasPrefix(modelLower, "deepseek-v4") ||
		strings.HasPrefix(modelLower, "deepseek-flash") {
		return true
	}

	// Google Gemini / Gemma reasoning models (Gemini 2.5, Gemini 3.x, Gemma 4).
	if GeminiSupportsThinking(modelLower) {
		return true
	}

	// X-AI Grok reasoning models
	if strings.HasPrefix(modelLower, "grok-3-mini") ||
		(strings.HasPrefix(modelLower, "grok-4") && !strings.Contains(modelLower, "-non-reasoning")) ||
		(strings.HasPrefix(modelLower, "grok-5") && !strings.Contains(modelLower, "-non-reasoning")) ||
		strings.HasPrefix(modelLower, "grok-build") ||
		strings.Contains(modelLower, "grok-code-fast") ||
		modelLower == "grok-latest" {
		return true
	}

	// Z-AI GLM reasoning models (Zhipu AI)
	if strings.HasPrefix(modelLower, "glm-4.5") ||
		strings.HasPrefix(modelLower, "glm-4.6") ||
		strings.HasPrefix(modelLower, "glm-4.7") ||
		strings.HasPrefix(modelLower, "glm-5") ||
		modelLower == "glm-latest" || modelLower == "glm-flash-latest" {
		return true
	}

	if strings.HasPrefix(modelLower, "labs-leanstral") {
		return true
	}

	// Qwen reasoning models. Qwen3.x thinking is user-toggleable with configurable
	// sampling, so the bare qwen3 prefix must not force temperature pinning.
	if (strings.HasPrefix(modelLower, "qwen") && ThinkingMarkedInName(modelLower)) ||
		strings.HasPrefix(modelLower, "qwq") || strings.HasPrefix(modelLower, "qvq") ||
		strings.Contains(modelLower, "qwq-") || strings.Contains(modelLower, "qvq-") ||
		QwenThinkingRequiresStream(modelLower) ||
		QwenThinkingEnabledByFlag(modelLower) ||
		qwenReasonsUnasked(modelLower) {
		return true
	}

	// Minimax reasoning models
	if strings.HasPrefix(modelLower, "minimax-m") && !strings.Contains(modelLower, "-her") {
		return true
	}

	// Moonshot AI Kimi reasoning models
	if strings.Contains(modelLower, "kimi-") &&
		(strings.Contains(modelLower, "k2-thinking") ||
			strings.Contains(modelLower, "2.5") ||
			strings.Contains(modelLower, "2.6") ||
			strings.Contains(modelLower, "2.7") ||
			strings.Contains(modelLower, "k3") ||
			strings.Contains(modelLower, "dev-72b")) ||
		modelLower == "kimi-latest" {
		return true
	}

	// Perplexity reasoning models
	if strings.Contains(modelLower, "sonar-") &&
		(strings.Contains(modelLower, "deep-research") ||
			strings.Contains(modelLower, "reasoning") ||
			strings.Contains(modelLower, "pro-search")) {
		return true
	}

	// Other reasoning models
	if (strings.Contains(modelLower, "aion-") && !strings.Contains(modelLower, "aion-rp")) ||
		(strings.Contains(modelLower, "olmo-") && strings.Contains(modelLower, "-think")) ||
		strings.Contains(modelLower, "nova-2-lite") ||
		hasGeneration(modelLower, "amazon-ergo-1.0") ||
		strings.Contains(modelLower, "trinity-mini") ||
		strings.Contains(modelLower, "ernie-4.5") ||
		strings.Contains(modelLower, "seed-1.6") ||
		strings.Contains(modelLower, "cogito-v2") ||
		(strings.Contains(modelLower, "lfm-") && strings.Contains(modelLower, "-thinking")) ||
		strings.HasPrefix(modelLower, "lfm-2.5") ||
		strings.Contains(modelLower, "seed-2-1") ||
		strings.Contains(modelLower, "inkling") ||
		strings.Contains(modelLower, "deephermes") ||
		strings.Contains(modelLower, "hermes-4-") ||
		(strings.Contains(modelLower, "nemotron") && !nvidiaNonChatSurface(modelLower)) ||
		strings.Contains(modelLower, "intellect-3") ||
		strings.Contains(modelLower, "step3") ||
		strings.Contains(modelLower, "hunyuan-a13b") ||
		strings.Contains(modelLower, "chimera") ||
		(strings.Contains(modelLower, "mimo-v2") && !strings.Contains(modelLower, "-tts")) ||
		strings.Contains(modelLower, "tongyi-deepresearch") {
		return true
	}

	// Additional reasoning families from the current OpenRouter catalog. Matched by
	// the distinctive part of the model name so detection works both on OpenRouter
	// (with a provider prefix, stripped above) and on the original provider.
	if strings.HasPrefix(modelLower, "seed-2.0") ||
		strings.HasPrefix(modelLower, "step-3") ||
		strings.HasPrefix(modelLower, "north-mini") ||
		strings.HasPrefix(modelLower, "mercury-2") ||
		strings.HasPrefix(modelLower, "ring-2.6") ||
		strings.HasPrefix(modelLower, "muse-spark") ||
		mistralReasons(modelLower) ||
		strings.HasPrefix(modelLower, "magistral") ||
		strings.HasPrefix(modelLower, "nex-n2") ||
		strings.HasPrefix(modelLower, "perceptron-mk") ||
		strings.HasPrefix(modelLower, "laguna-") ||
		strings.HasPrefix(modelLower, "reka-flash-3") ||
		strings.HasPrefix(modelLower, "fugu-ultra") ||
		strings.HasPrefix(modelLower, "hy3") ||
		strings.HasPrefix(modelLower, "hy4") ||
		strings.HasPrefix(modelLower, "solar-pro-3") ||
		strings.HasPrefix(modelLower, "solar-pro4") ||
		strings.HasPrefix(modelLower, "ling-3.0") ||
		strings.HasPrefix(modelLower, "longcat-2") ||
		strings.Contains(modelLower, "trinity-large-thinking") {
		return true
	}

	return false
}

// ThinkingOptIn reports whether the model reasons only when a request asks it to.
func ThinkingOptIn(model string) bool {
	if OpenAIThinkingOptIn(model) || QwenThinkingEnabledByFlag(model) {
		return true
	}
	for _, form := range modelSpellings(model) {
		if mistralReasons(form) && !IsMistralLarge4(form) && !strings.HasPrefix(form, "mistral-5-") || strings.HasPrefix(form, "magistral") ||
			strings.HasPrefix(form, "ernie-4.5") {
			return true
		}
		for _, prefix := range []string{"solar-pro-3", "solar-pro4", "deepseek-v3.1", "deepseek-chat-v3.1", "deepseek-v3.2"} {
			if strings.HasPrefix(form, prefix) {
				return true
			}
		}
	}
	return false
}

// ThinkingMarkedInName reports whether the model name selects a routing variant
// that already runs with thinking on, not merely a model capable of thinking.
func ThinkingMarkedInName(model string) bool {
	m := strings.ToLower(model)
	const marker = "thinking"
	for i := 0; i < len(m); {
		idx := strings.Index(m[i:], marker)
		if idx == -1 {
			return false
		}
		start, end := i+idx, i+idx+len(marker)
		if !letterAt(m, start-1) && !letterAt(m, end) {
			return true
		}
		i = end
	}
	return false
}

func letterAt(s string, i int) bool {
	return i >= 0 && i < len(s) && s[i] >= 'a' && s[i] <= 'z'
}

func isAlpha(s string) bool {
	for i := range len(s) {
		if s[i] < 'a' || s[i] > 'z' {
			return false
		}
	}
	return true
}

func qwenReasonsUnasked(model string) bool {
	for _, prefix := range []string{"qwen3.5", "qwen3.6", "qwen3.7", "qwen3.8"} {
		if strings.HasPrefix(model, prefix) {
			return true
		}
	}
	return false
}
