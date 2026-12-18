package reasoning

import "testing"

func TestGeminiPredicatesAgreeAcrossNameForms(t *testing.T) {
	t.Parallel()

	assertGeminiPredicatesAgree(t, [][]string{
		{
			"gemini-2.5-flash",
			"Gemini-2.5-Flash",
			"google/gemini-2.5-flash",
			"models/gemini-2.5-flash",
			"projects/p/locations/us-central1/publishers/google/models/gemini-2.5-flash",
			"projects/claude-team/locations/us-central1/publishers/google/models/gemini-2.5-flash",
			"projects/gemma-1-lab/locations/us-central1/publishers/google/models/gemini-2.5-flash",
			"projects/gemini-3-lab/locations/us-central1/publishers/google/models/gemini-2.5-flash",
		},
		{
			"gemini-2.5-pro",
			"projects/flash-lite-team/locations/us-central1/publishers/google/models/gemini-2.5-pro",
		},
		{
			"gemini-3-pro-preview",
			"projects/p/locations/global/publishers/google/models/gemini-3-pro-preview",
		},
		{
			"gemma-4-27b-it",
			"projects/p/locations/us-central1/publishers/google/models/gemma-4-27b-it",
		},
		{
			"text-bison",
			"projects/gemini-2.5-lab/locations/us-central1/publishers/google/models/text-bison",
		},
	})
}

func TestGemini4PredicatesAgreeAcrossNameForms(t *testing.T) {
	t.Parallel()

	assertGeminiPredicatesAgree(t, [][]string{
		{
			"gemini-4-carbon",
			"Gemini-4-Carbon",
			"models/gemini-4-carbon",
			"google/gemini-4-carbon",
			"gemini-4-carbon-preview",
			"gemini-4-carbon-2026-11-10",
			"gemini-4-argon",
			"models/gemini-4-argon",
			"google/gemini-4-argon",
			"projects/p/locations/us-central1/publishers/google/models/gemini-4-carbon",
		},
		{
			"gemini-4-hydrogen",
			"models/gemini-4-hydrogen",
			"google/gemini-4-hydrogen",
			"gemini-4-hydrogen-preview",
			"gemini-4-hydrogen-001",
			"projects/p/locations/us-central1/publishers/google/models/gemini-4-hydrogen",
		},
		{
			"gemini-4-neon",
			"models/gemini-4-neon",
			"google/gemini-4-neon",
			"gemini-4-neon-preview",
			"gemini-4-neon-2026-11-18",
			"projects/p/locations/us-central1/publishers/google/models/gemini-4-neon",
		},
		{
			"gemini-4-helium",
			"models/gemini-4-helium",
			"google/gemini-4-helium",
			"gemini-4-helium-preview",
			"gemini-helium",
			"models/gemini-helium",
			"google/gemini-helium",
			"gemini-helium-preview",
			"projects/p/locations/us-central1/publishers/google/models/gemini-4-helium",
		},
	})
}

func assertGeminiPredicatesAgree(t *testing.T, groups [][]string) {
	t.Helper()

	for _, group := range groups {
		canonical := group[0]
		want := struct {
			thinking     bool
			level        bool
			canDisable   bool
			offByDefault bool
			nonThinking  bool
			off          OffWire
		}{
			GeminiSupportsThinking(canonical),
			GeminiUsesThinkingLevel(canonical),
			GeminiCanDisable(canonical),
			GeminiThinkingOffByDefault(canonical),
			geminiKnownNonThinking(canonical),
			ResolveOff(canonical, ProviderGoogleAI),
		}

		for _, form := range group[1:] {
			t.Run(form, func(t *testing.T) {
				t.Parallel()
				if got := GeminiSupportsThinking(form); got != want.thinking {
					t.Errorf("GeminiSupportsThinking = %v, want %v (as %s)", got, want.thinking, canonical)
				}
				if got := GeminiUsesThinkingLevel(form); got != want.level {
					t.Errorf("GeminiUsesThinkingLevel = %v, want %v (as %s)", got, want.level, canonical)
				}
				if got := GeminiCanDisable(form); got != want.canDisable {
					t.Errorf("GeminiCanDisable = %v, want %v (as %s)", got, want.canDisable, canonical)
				}
				if got := GeminiThinkingOffByDefault(form); got != want.offByDefault {
					t.Errorf("GeminiThinkingOffByDefault = %v, want %v (as %s)", got, want.offByDefault, canonical)
				}
				if got := geminiKnownNonThinking(form); got != want.nonThinking {
					t.Errorf("geminiKnownNonThinking = %v, want %v (as %s)", got, want.nonThinking, canonical)
				}
				if got := ResolveOff(form, ProviderGoogleAI); got != want.off {
					t.Errorf("ResolveOff = %v, want %v (as %s)", got, want.off, canonical)
				}
			})
		}
	}
}
