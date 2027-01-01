package reasoning

import (
	"slices"
	"strings"
)

// IsNovaReasoningModel reports whether the Bedrock model takes Amazon Nova's
// reasoningConfig.
func IsNovaReasoningModel(model string) bool {
	base := baseModelName(model)
	return strings.Contains(base, "amazon.nova-2-lite")
}

func NovaEffort(effort string) string {
	switch strings.ToLower(effort) {
	case "minimal", "low":
		return "low"
	case "medium":
		return "medium"
	default:
		return "high"
	}
}

const NovaDelegatedEffort = "medium"

func NovaEfforts() []string {
	return []string{"low", "medium", "high"}
}

func NovaClearsInferenceConfigAt(effort string) bool {
	return NovaEffort(effort) == "high"
}

const NovaMinSampling = 0.00001

func NovaClampTemperature(model string, temperature float64) float64 {
	return novaClampSampling(model, temperature)
}

func NovaClampTopP(model string, topP float64) float64 {
	return novaClampSampling(model, topP)
}

func BedrockCachesFiveMinutesOnly(model string) bool {
	if _, id, ok := claudeID(claudeName(model)); ok {
		tier, major, minor, ok := claudeVersion(id)
		return ok && claudeReleases[tier] != nil && (major < 4 || major == 4 && minor < 5)
	}
	return isNovaUnderstandingModel(model)
}

func novaClampSampling(model string, v float64) float64 {
	if isNovaUnderstandingModel(model) {
		return min(max(v, NovaMinSampling), 1)
	}
	return v
}

func isNovaUnderstandingModel(model string) bool {
	m := bedrockModelWithoutRegion(model)
	for _, family := range []string{"amazon.nova-micro", "amazon.nova-lite", "amazon.nova-pro", "amazon.nova-premier", "amazon.nova-2-"} {
		if strings.HasPrefix(m, family) {
			return true
		}
	}
	return false
}

// IsBedrockAlwaysReasoningModel reports whether the Bedrock family reasons on
// every request and takes no thinking configuration alongside it.
func IsBedrockAlwaysReasoningModel(model string) bool {
	return strings.Contains(baseModelName(model), "deepseek.r1")
}

// IsBedrockNonReasoningModel reports whether the model is in
// bedrockNonReasoningModels: Bedrock models whose AWS model card lists neither
// reasoning support nor a request field that controls it.
func IsBedrockNonReasoningModel(model string) bool {
	return slices.Contains(bedrockNonReasoningModels, bedrockModelWithoutRegion(model))
}

var bedrockNonReasoningModels = []string{"zai.glm-4.7", "zai.glm-4.7-flash", "zai.glm-5"}

// BedrockSupportsStructuredOutput reports whether the AWS model card of a
// non-Claude Bedrock model lists structured outputs for the bedrock-runtime
// endpoint. Claude follows ClaudeSupportsStructuredOutputOnBedrock.
func BedrockSupportsStructuredOutput(model string) bool {
	return slices.Contains(bedrockStructuredOutputModels, bedrockModelWithoutRegion(model))
}

var bedrockStructuredOutputModels = []string{
	"amazon.ergo-1.0",
	"deepseek.v3-v1:0", "deepseek.v3.1", "deepseek.v3.2",
	"google.gemma-3-12b-it", "google.gemma-3-27b-it",
	"minimax.minimax-m2", "minimax.minimax-m2.1", "minimax.minimax-m2.5",
	"mistral.devstral-2-123b", "mistral.magistral-small-2509", "mistral.ministral-3-14b-instruct",
	"mistral.ministral-3-8b-instruct", "mistral.ministral-3-3b-instruct", "mistral.mistral-large-3-675b-instruct",
	"mistral.voxtral-mini-3b-2507", "mistral.voxtral-small-24b-2507",
	"moonshot.kimi-k2-thinking", "moonshotai.kimi-k2-thinking", "moonshotai.kimi-k2.5", "moonshotai.kimi-k3",
	"moonshotai.kimi-k3.1",
	"nvidia.nemotron-nano-12b-v2", "nvidia.nemotron-nano-3-30b", "nvidia.nemotron-nano-9b-v2",
	"nvidia.nemotron-super-3-120b",
	"openai.gpt-5.6-luna", "openai.gpt-5.6-sol", "openai.gpt-5.6-terra",
	"openai.gpt-6-astra", "openai.gpt-6-luna", "openai.gpt-6-sol", "openai.gpt-6.1-sol",
	"openai.gpt-6.1-terra", "openai.gpt-6.2-sol", "openai.gpt-6.2-astra", "openai.gpt-6.2-cyber", "openai.gpt-6.3-astra",
	"openai.gpt-oss-120b", "openai.gpt-oss-120b-1:0", "openai.gpt-oss-20b",
	"openai.gpt-oss-20b-1:0", "openai.gpt-oss-safeguard-120b", "openai.gpt-oss-safeguard-20b",
	"qwen.qwen3-235b-a22b-2507", "qwen.qwen3-235b-a22b-2507-v1:0", "qwen.qwen3-32b", "qwen.qwen3-32b-v1:0",
	"qwen.qwen3-coder-30b-a3b-instruct", "qwen.qwen3-coder-30b-a3b-v1:0", "qwen.qwen3-coder-480b-a35b-instruct",
	"qwen.qwen3-coder-480b-a35b-v1:0", "qwen.qwen3-coder-next", "qwen.qwen3-next-80b-a3b",
	"qwen.qwen3-next-80b-a3b-instruct",
	"writer.palmyra-vision-7b",
	"xai.grok-4.7",
	"zai.glm-4.7", "zai.glm-4.7-flash", "zai.glm-5", "zai.glm-5.3", "zai.glm-5.4",
}

func bedrockLists(model string) bool {
	return slices.Contains(bedrockStructuredOutputModels, stripBedrockRegion(baseModelName(model)))
}

func BedrockStructuredOutputNeedsStrict(model string) bool {
	m := bedrockModelWithoutRegion(model)
	return strings.HasPrefix(m, "openai.gpt-5.6-") || strings.HasPrefix(m, "openai.gpt-6")
}

func BedrockSchemaOnNonStreamingOnly(model string) bool {
	m := bedrockModelWithoutRegion(model)
	return BedrockStructuredOutputNeedsStrict(model) &&
		!strings.HasPrefix(m, "openai.gpt-6.1-sol") && !strings.HasPrefix(m, "openai.gpt-6.2-sol")
}

var bedrockToolsWithoutAStream = []string{
	"meta.llama3-1-", "meta.llama3-3-", "meta.llama4-",
	"mistral.mistral-large-24", "mistral.pixtral-large-2502",
	"writer.palmyra-x",
}

// BedrockTakesToolsOnlyUnstreamed names the models that answer a tool list on
// Converse and refuse it on ConverseStream.
func BedrockTakesToolsOnlyUnstreamed(model string) bool {
	m := bedrockModelWithoutRegion(model)
	return slices.ContainsFunc(bedrockToolsWithoutAStream, func(prefix string) bool { return strings.HasPrefix(m, prefix) })
}

var bedrockRegionPrefixes = []string{"us-gov.", "apac.", "global.", "us.", "eu.", "au.", "jp.", "in.", "ca."}

func bedrockModelWithoutRegion(model string) string {
	base := baseModelName(model)
	for _, prefix := range bedrockRegionPrefixes {
		if trimmed, found := strings.CutPrefix(base, prefix); found {
			base = trimmed
			break
		}
	}
	if _, bare := splitPlatformPrefix(base); bare != base {
		if documented, inherited := InheritedModel(base); inherited {
			return strings.TrimSuffix(base, bare) + documented
		}
	}
	return base
}

// bedrockEffortNoneModels are the models whose AWS model card lists the reasoning effort "none".
var bedrockEffortNoneModels = []string{
	"openai.gpt-6-luna", "openai.gpt-6-sol", "openai.gpt-daybreak-blue-6-luna", "openai.gpt-daybreak-blue-6-sol", "xai.grok-4.3",
}

func bedrockOffWire(model string) OffWire {
	m := bedrockModelWithoutRegion(model)
	switch {
	case slices.Contains(bedrockEffortNoneModels, m):
		return OffEffortNone
	case strings.HasPrefix(m, "openai.") && !OpenAIThinkingOptIn(model):
		return OffUnsupported
	}
	return omitUnlessMandatory(model)
}

// IsGptOssModel reports whether the model is one of OpenAI's gpt-oss models,
// in any host's spelling.
func IsGptOssModel(model string) bool {
	for _, form := range modelSpellings(model) {
		if strings.HasPrefix(form, "gpt-oss") {
			return true
		}
	}
	return false
}

var gptOssCaps = OpenAIReasoningCaps{Known: true, Efforts: []string{"low", "medium", "high"}}

func GptOssEffort(effort string) string {
	return gptOssCaps.ClampEffort(strings.ToLower(effort))
}

func GptOssEfforts() []string {
	return slices.Clone(gptOssCaps.Efforts)
}

var bedrockGLMEfforts = map[string][]string{
	"zai.glm-5.3": {"low", "medium", "high", "xhigh", "max"},
	"zai.glm-5.4": {"low", "high", "max"},
}

func BedrockGLMEfforts(model string) []string {
	return slices.Clone(bedrockGLMEfforts[bedrockModelWithoutRegion(model)])
}

func BedrockGLMEffort(model, effort string) string {
	return ClampEffortTo(strings.ToLower(effort), BedrockGLMEfforts(model))
}

// IsGrokModel reports whether the Bedrock model belongs to the xAI Grok family.
func IsGrokModel(model string) bool {
	return strings.Contains(baseModelName(model), "xai.grok")
}

// GrokEffort maps a requested effort onto what the model accepts. Only the
// generations that kept none can carry it; a request to disable a model that
// always reasons leaves the field off the wire rather than inventing a level.
func GrokEffort(model, effort string) string {
	switch strings.ToLower(effort) {
	case "none":
		if mandatoryThinking(model) {
			return ""
		}
		return "none"
	case "minimal", "low":
		return "low"
	case "medium":
		return "medium"
	case "high":
		return "high"
	case "xhigh", "max":
		return "xhigh"
	default:
		return ""
	}
}

// BedrockExplainsRefusals reports whether Converse can be asked for the stop_details of the model's refusals.
func BedrockExplainsRefusals(model string) bool {
	return ClaudeFrom(model, 5, 0)
}

func BedrockRejectsReasoningReplay(model string) bool {
	m := bedrockModelWithoutRegion(model)
	return strings.HasPrefix(m, "moonshotai.kimi-k3") || strings.HasPrefix(m, "deepseek.r1-")
}
