package ollama

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
)

type showServer struct {
	shows atomic.Int32
	chats atomic.Int32
	body  atomic.Value
}

func newShowServer(t *testing.T, show string) (*showServer, *LLM) {
	t.Helper()

	s := &showServer{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		switch r.URL.Path {
		case "/api/show":
			s.shows.Add(1)
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, show)
		case "/api/chat":
			s.chats.Add(1)
			s.body.Store(body)
			w.Header().Set("Content-Type", "application/x-ndjson")
			_, _ = io.WriteString(w, `{"model":"m","message":{"role":"assistant","content":"ok"},"done":true,"done_reason":"stop"}`+"\n")
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(srv.Close)

	llm, err := New(WithServerURL(srv.URL), WithModel("m"))
	require.NoError(t, err)
	return s, llm
}

func (s *showServer) sentThink(t *testing.T) (any, bool) {
	t.Helper()

	var got map[string]any
	require.NoError(t, json.Unmarshal(s.body.Load().([]byte), &got))
	think, ok := got["think"]
	return think, ok
}

func ask(t *testing.T, llm *LLM, opts ...llms.CallOption) (*llms.ContentResponse, error) {
	t.Helper()
	return llm.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, opts...)
}

func reasoningWarnings(resp *llms.ContentResponse) []llms.Warning {
	var found []llms.Warning
	for _, w := range resp.Warnings {
		if w.Option == "WithReasoning" {
			found = append(found, w)
		}
	}
	return found
}

func offWarnings(resp *llms.ContentResponse) []llms.Warning {
	var found []llms.Warning
	for _, w := range resp.Warnings {
		if w.Option == "WithReasoningDisabled" {
			found = append(found, w)
		}
	}
	return found
}

func lowestLevelForOff(model string) llms.Warning {
	return llms.Warning{
		Kind: llms.WarningSubstitute, Option: "WithReasoningDisabled", Model: model, Asked: "off", Sent: "false",
		Reason: "this model has no off switch, only a lowest thinking level",
	}
}

func TestAModelTheServerListsWithoutThinkingGetsNoThink(t *testing.T) {
	t.Parallel()

	s, llm := newShowServer(t, `{"capabilities":["completion","tools","vision"]}`)
	resp, err := ask(t, llm, llms.WithReasoning(llms.ReasoningHigh, 0))
	require.NoError(t, err)

	_, sent := s.sentThink(t)
	assert.False(t, sent, "a local server answers 400 to think on a model without the thinking capability")
	assert.Equal(t, []llms.Warning{{
		Kind: llms.WarningDrop, Option: "WithReasoning", Model: "m", Asked: "high",
		Reason: "the server lists no thinking capability for this model and refuses think for it",
	}}, reasoningWarnings(resp))
}

func TestTheThinkValueFollowsTheValuesTheServerLists(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		name   string
		values string
		effort llms.ReasoningEffort
		sent   any
	}{
		{"a listed level travels as itself", `[false,"high","max"],"default":"high"`, llms.ReasoningHigh, "high"},
		{"an unlisted level becomes the nearest higher one on a tie", `["low","high","max"],"default":"max"`, llms.ReasoningMedium, "high"},
		{"high on a Qwen 3.8 is xhigh, as Alibaba reads it", `[false,"low","medium","xhigh"],"default":"xhigh"`, llms.ReasoningHigh, "xhigh"},
		{"the order of the list does not decide a tie", `["high","low"],"default":"high"`, llms.ReasoningMedium, "high"},
		{"a level nobody ranks is passed over", `["turbo","high"],"default":"high"`, llms.ReasoningLow, "high"},
		{"an effort above the list becomes its top level", `["low","medium","high"],"default":"medium"`, llms.ReasoningXHigh, "high"},
		{"a model that lists only switches gets true", `[false,true],"default":true`, llms.ReasoningHigh, true},
		{"a model that thinks only when asked gets true", `[false,true],"default":false`, llms.ReasoningHigh, true},
		{"a model that lists only true gets true", `[true],"default":true`, llms.ReasoningLow, true},
		{"an effort above every listed level takes true when true is listed", `[false,true,"medium"],"default":true`, llms.ReasoningHigh, true},
		{"an effort below the listed levels takes the nearest level beside true", `[false,true,"medium"],"default":true`, llms.ReasoningLow, "medium"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			s, llm := newShowServer(t,
				`{"capabilities":["completion","thinking","tools"],"thinking":{"values":`+tc.values+`}}`)
			resp, err := ask(t, llm, llms.WithReasoning(tc.effort, 0))
			require.NoError(t, err)

			think, sent := s.sentThink(t)
			require.True(t, sent)
			assert.Equal(t, tc.sent, think)

			if tc.sent == string(tc.effort) {
				assert.Empty(t, reasoningWarnings(resp))
				return
			}
			assert.Equal(t, []llms.Warning{{
				Kind: llms.WarningSubstitute, Option: "WithReasoning", Model: "m",
				Asked: string(tc.effort), Sent: jsonText(tc.sent),
				Reason: "the server lists the think values this model takes and this effort is not among them",
			}}, reasoningWarnings(resp))
		})
	}
}

func jsonText(v any) string {
	b, _ := json.Marshal(v)
	var s string
	if json.Unmarshal(b, &s) == nil {
		return s
	}
	return string(b)
}

func TestTurningOffAModelThatListsNoFalseSendsFalseAndReportsTheLowestLevel(t *testing.T) {
	t.Parallel()

	for _, values := range []string{`["low","high","max"],"default":"max"`, `[true],"default":true`,
		`["low","medium","high"],"default":"medium"`} {
		t.Run(values, func(t *testing.T) {
			t.Parallel()

			s, llm := newShowServer(t,
				`{"capabilities":["completion","thinking"],"thinking":{"values":`+values+`}}`)
			resp, err := ask(t, llm, llms.WithReasoningDisabled())
			require.NoError(t, err)

			think, sent := s.sentThink(t)
			require.True(t, sent)
			assert.Equal(t, false, think)
			assert.Equal(t, []llms.Warning{lowestLevelForOff("m")}, offWarnings(resp))
		})
	}
}

func TestTurningOffAModelTheServerCanSwitchOffSendsFalseWithoutAWarning(t *testing.T) {
	t.Parallel()

	for _, show := range []string{
		`{"capabilities":["completion","thinking"],"thinking":{"values":[false,"low","high"],"default":"low"}}`,
		`{"capabilities":["completion","tools"]}`,
	} {
		for _, model := range []string{"m", "gpt-oss:20b", "glm-5.3", "minimax-m2.7"} {
			s, llm := newShowServer(t, show)
			resp, err := ask(t, llm, llms.WithModel(model), llms.WithReasoningDisabled())
			require.NoError(t, err)

			think, sent := s.sentThink(t)
			require.True(t, sent)
			assert.Equal(t, false, think, "%s on %s", model, show)
			assert.Empty(t, offWarnings(resp), "%s: what the server says of the model decides before its name: %s", model, show)
		}
	}
}

func TestAThinkingModelWithoutAUsableDescriptorKeepsTheNamedLevels(t *testing.T) {
	t.Parallel()

	for name, show := range map[string]string{
		"no descriptor":                         `{"capabilities":["completion","thinking","tools"]}`,
		"a default outside the values it lists": `{"capabilities":["thinking"],"thinking":{"values":["low","high"],"default":"max"}}`,
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			s, llm := newShowServer(t, show)
			_, err := ask(t, llm, llms.WithReasoning(llms.ReasoningXHigh, 0))
			require.NoError(t, err)

			think, sent := s.sentThink(t)
			require.True(t, sent)
			assert.Equal(t, true, think, "without a usable descriptor only low, medium, high and max travel as levels")
		})
	}
}

func TestTheServerIsAskedOncePerModelAndOnlyWhenThinkingIsSet(t *testing.T) {
	t.Parallel()

	s, llm := newShowServer(t, `{"capabilities":["completion","thinking"],"thinking":{"values":[false,true],"default":true}}`)

	_, err := ask(t, llm)
	require.NoError(t, err)
	_, err = ask(t, llm, llms.WithAdaptiveReasoning(""))
	require.NoError(t, err)
	assert.Zero(t, s.shows.Load(), "a call that sets no thinking or leaves the depth to the model costs no extra request")

	for range 3 {
		_, err = ask(t, llm, llms.WithReasoning(llms.ReasoningHigh, 0))
		require.NoError(t, err)
	}
	assert.Equal(t, int32(1), s.shows.Load())
}

func TestABudgetWithoutAnEffortIsReportedOnceOnADescribedModel(t *testing.T) {
	t.Parallel()

	s, llm := newShowServer(t, `{"capabilities":["thinking"],"thinking":{"values":[false,"medium","high"],"default":"high"}}`)
	resp, err := ask(t, llm, llms.WithMaxTokens(4096), llms.WithReasoning(llms.ReasoningNone, 800))
	require.NoError(t, err)

	think, sent := s.sentThink(t)
	require.True(t, sent)
	warnings := reasoningWarnings(resp)
	require.Len(t, warnings, 1, "%v", warnings)
	assert.Equal(t, "800", warnings[0].Asked)
	assert.Equal(t, jsonText(think), warnings[0].Sent)
}

func TestABudgetOnAModelThatDoesNotThinkIsReportedAsTheBudget(t *testing.T) {
	t.Parallel()

	_, llm := newShowServer(t, `{"capabilities":["completion"]}`)
	resp, err := ask(t, llm, llms.WithMaxTokens(4096), llms.WithReasoning(llms.ReasoningNone, 800))
	require.NoError(t, err)

	warnings := reasoningWarnings(resp)
	require.Len(t, warnings, 1, "%v", warnings)
	assert.Equal(t, "800", warnings[0].Asked)
	assert.Equal(t, llms.WarningDrop, warnings[0].Kind)
}

func TestAModelWhoseOnlyValueIsFalseGetsNoThink(t *testing.T) {
	t.Parallel()

	s, llm := newShowServer(t, `{"thinking":{"values":[false],"default":false}}`)
	resp, err := ask(t, llm, llms.WithReasoning(llms.ReasoningHigh, 0))
	require.NoError(t, err)

	_, sent := s.sentThink(t)
	assert.False(t, sent, "the docs read values [false] as a model that does not think")
	require.Len(t, reasoningWarnings(resp), 1)
	assert.Equal(t, llms.WarningDrop, reasoningWarnings(resp)[0].Kind)
}

func TestADescriptorCountsWithoutACapabilityList(t *testing.T) {
	t.Parallel()

	s, llm := newShowServer(t, `{"thinking":{"values":["low","high","max"],"default":"max"}}`)
	_, err := ask(t, llm, llms.WithReasoning(llms.ReasoningMedium, 0))
	require.NoError(t, err)

	think, sent := s.sentThink(t)
	require.True(t, sent)
	assert.Equal(t, "high", think)
}

func TestTurningOffAModelWithoutTheThinkingCapabilitySendsFalse(t *testing.T) {
	t.Parallel()

	s, llm := newShowServer(t, `{"capabilities":["completion","tools"]}`)
	_, err := ask(t, llm, llms.WithReasoningDisabled())
	require.NoError(t, err)

	think, sent := s.sentThink(t)
	require.True(t, sent)
	assert.Equal(t, false, think, "the server refuses only a truthy think on such a model")
}

func newFailingShowServer(t *testing.T, status int) (*showServer, *LLM) {
	t.Helper()

	s := &showServer{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		if r.URL.Path != "/api/chat" {
			s.shows.Add(1)
			w.WriteHeader(status)
			_, _ = io.WriteString(w, `{"error":"not served here"}`)
			return
		}
		s.chats.Add(1)
		s.body.Store(body)
		w.Header().Set("Content-Type", "application/x-ndjson")
		_, _ = io.WriteString(w, `{"model":"m","message":{"role":"assistant","content":"ok"},"done":true,"done_reason":"stop"}`+"\n")
	}))
	t.Cleanup(srv.Close)

	llm, err := New(WithServerURL(srv.URL), WithModel("m"))
	require.NoError(t, err)
	return s, llm
}

func TestAShowThatFailsLeavesTheThinkToTheModelNameWithAWarning(t *testing.T) {
	t.Parallel()

	for name, status := range map[string]int{
		"a server error":                    http.StatusInternalServerError,
		"a proxy that serves only the chat": http.StatusNotFound,
	} {
		for _, tc := range []struct {
			options     []llms.CallOption
			option      string
			asked, sent string
			think       any
		}{
			{[]llms.CallOption{llms.WithReasoning(llms.ReasoningHigh, 0)}, "WithReasoning", "high", "high", "high"},
			{[]llms.CallOption{llms.WithReasoning(llms.ReasoningXHigh, 0)}, "WithReasoning", "xhigh", "true", true},
			{
				[]llms.CallOption{llms.WithMaxTokens(4096), llms.WithReasoning(llms.ReasoningNone, 800)},
				"WithReasoning", "800", "low", "low",
			},
			{[]llms.CallOption{llms.WithReasoningDisabled()}, "WithReasoningDisabled", "off", "false", false},
		} {
			t.Run(name+" "+tc.asked, func(t *testing.T) {
				t.Parallel()

				s, llm := newFailingShowServer(t, status)
				for range 2 {
					resp, err := ask(t, llm, tc.options...)
					require.NoError(t, err)

					think, sent := s.sentThink(t)
					require.True(t, sent)
					assert.Equal(t, tc.think, think)
					assert.True(t, slices.ContainsFunc(resp.Warnings, func(w llms.Warning) bool {
						return w.Kind == llms.WarningSubstitute && w.Option == tc.option && w.Asked == tc.asked &&
							w.Sent == tc.sent && strings.Contains(w.Reason, "show model")
					}), "%v", resp.Warnings)
				}
				assert.Equal(t, int32(2), s.shows.Load(), "a failed show is asked again on the next call")
			})
		}
	}
}

func TestAShowCutByTheContextStopsTheCallBeforeTheChat(t *testing.T) {
	t.Parallel()

	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		release := make(chan struct{})
		var chats atomic.Int32
		rt := showRoundTripper(func(req *http.Request) (*http.Response, error) {
			if err := req.Context().Err(); err != nil {
				return nil, err
			}
			if req.URL.Path == "/api/chat" {
				chats.Add(1)
				return showHTTPResponse(http.StatusOK, "application/x-ndjson", `{}`+"\n"), nil
			}
			_, _ = io.Copy(io.Discard, req.Body)
			cancel()
			select {
			case <-req.Context().Done():
				return nil, req.Context().Err()
			case <-release:
				return showHTTPResponse(http.StatusOK, "application/json", `{}`), nil
			case <-time.After(5 * time.Second):
				return showHTTPResponse(http.StatusOK, "application/json", `{}`), nil
			}
		})

		llm, err := New(WithServerURL("http://ollama.test"), WithModel("m"),
			WithHTTPClient(&http.Client{Transport: rt}))
		require.NoError(t, err)

		start := time.Now()
		_, err = llm.GenerateContent(ctx, []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
			llms.WithReasoning(llms.ReasoningHigh, 0))
		elapsed := time.Since(start)
		close(release)

		require.ErrorIs(t, err, context.Canceled)
		assert.Zero(t, chats.Load())
		assert.Less(t, elapsed, time.Second)
	})
}

func TestAnOllamaGemmaTagIsAListedReleaseNotAnInheritedOne(t *testing.T) {
	t.Parallel()

	_, llm := newShowServer(t, `{"capabilities":["completion","thinking"],"thinking":{"values":[false,true],"default":false}}`)
	for _, model := range []string{"gemma4:31b", "gemma4", "gemma3:27b"} {
		resp, err := ask(t, llm, llms.WithModel(model))
		require.NoError(t, err)
		for _, w := range resp.Warnings {
			assert.NotEqual(t, llms.WarningInherit, w.Kind, "%s: %+v", model, w)
		}
	}
}

func TestTurningOffAModelWhoseThinkingIsForcedIsReportedEvenWhenTheServerCannotSay(t *testing.T) {
	t.Parallel()

	for _, show := range []string{`not json`, `{"capabilities":["completion","thinking","tools"]}`} {
		for model, forced := range map[string]bool{
			"gpt-oss:120b": true, "glm-5.3": true, "glm-5.3-flash": true, "minimax-m2.7": true,
			"kimi-k3": false, "ergo": false,
		} {
			s, llm := newShowServer(t, show)
			resp, err := ask(t, llm, llms.WithModel(model), llms.WithReasoningDisabled())
			require.NoError(t, err, model)

			think, sent := s.sentThink(t)
			require.True(t, sent, model)
			assert.Equal(t, false, think, model)
			assert.Equal(t, forced, slices.Contains(offWarnings(resp), lowestLevelForOff(model)), "%s: %+v", model, resp.Warnings)
		}
	}
}

func TestAnUnlistedVersionOfAForcedThinkerTurnsOffAsTheServerAllows(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		show   string
		forced bool
	}{
		{`{"capabilities":["completion","thinking"],"thinking":{"values":[false,"low","high"],"default":"high"}}`, false},
		{`{"capabilities":["completion","thinking"],"thinking":{"values":["low","high","max"],"default":"max"}}`, true},
		{`{"capabilities":["completion","thinking"]}`, true},
	} {
		s, llm := newShowServer(t, tc.show)
		resp, err := ask(t, llm, llms.WithModel("glm-6"), llms.WithReasoningDisabled())
		require.NoError(t, err, tc.show)

		think, sent := s.sentThink(t)
		require.True(t, sent)
		assert.Equal(t, false, think, tc.show)
		assert.Equal(t, int32(1), s.shows.Load(), "the server is asked about an inherited name")
		if tc.forced {
			assert.Equal(t, []llms.Warning{lowestLevelForOff("glm-6")}, offWarnings(resp), tc.show)
		} else {
			assert.Empty(t, offWarnings(resp), "the server lists false for the model, the release it follows does not decide")
		}
	}
}

func TestAModelTheTablesDoNotListFollowsWhatTheServerReports(t *testing.T) {
	t.Parallel()

	const levels = `{"capabilities":["completion","thinking","tools"],"thinking":{"values":[false,"low","high"],"default":"high"}}`
	for _, model := range []string{"ergo", "hy4", "glm-5.4"} {
		for _, tc := range []struct {
			name, show string
			option     llms.CallOption
			think      string
		}{
			{"a listed level", levels, llms.WithReasoning(llms.ReasoningHigh, 0), `,"think":"high"`},
			{"a level the server does not list", levels, llms.WithReasoning(llms.ReasoningMedium, 0), `,"think":"high"`},
			{"an off the server lists", levels, llms.WithReasoningDisabled(), `,"think":false`},
			{
				"a model that only switches", `{"capabilities":["completion","thinking"],"thinking":{"values":[false,true],"default":true}}`,
				llms.WithReasoning(llms.ReasoningHigh, 0), `,"think":true`,
			},
			{
				"a model without thinking", `{"capabilities":["completion","tools"]}`,
				llms.WithReasoning(llms.ReasoningHigh, 0), ``,
			},
		} {
			t.Run(model+" "+tc.name, func(t *testing.T) {
				t.Parallel()

				s, llm := newShowServer(t, tc.show)
				_, err := ask(t, llm, llms.WithModel(model), llms.WithMaxTokens(64), tc.option)
				require.NoError(t, err)
				assert.JSONEq(t, `{"model":"`+model+`","messages":[{"role":"user","content":"hi"}],"stream":false,`+
					`"format":"","options":{"num_predict":64}`+tc.think+`}`, string(s.body.Load().([]byte)))
				assert.Equal(t, int32(1), s.shows.Load())
			})
		}
	}
}

type showRoundTripper func(*http.Request) (*http.Response, error)

func (fn showRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	return fn(req)
}

func showHTTPResponse(status int, contentType, body string) *http.Response {
	return &http.Response{
		StatusCode: status,
		Header:     http.Header{"Content-Type": {contentType}},
		Body:       io.NopCloser(strings.NewReader(body)),
	}
}

func TestAHangingShowIsBoundedByFiveSeconds(t *testing.T) {
	t.Parallel()

	synctest.Test(t, func(t *testing.T) {
		var chats atomic.Int32
		var chatBody atomic.Value
		showDone := make(chan time.Duration, 1)
		start := time.Now()
		rt := showRoundTripper(func(req *http.Request) (*http.Response, error) {
			body, _ := io.ReadAll(req.Body)
			if req.URL.Path == "/api/show" {
				<-req.Context().Done()
				showDone <- time.Since(start)
				return nil, req.Context().Err()
			}
			if err := req.Context().Err(); err != nil {
				return nil, err
			}
			chats.Add(1)
			chatBody.Store(body)
			return showHTTPResponse(http.StatusOK, "application/x-ndjson",
				`{"model":"m","message":{"role":"assistant","content":"ok"},"done":true,"done_reason":"stop"}`+"\n"), nil
		})

		llm, err := New(WithServerURL("http://ollama.test"), WithModel("m"),
			WithHTTPClient(&http.Client{Transport: rt, Timeout: 10 * time.Minute}))
		require.NoError(t, err)

		resp, err := ask(t, llm, llms.WithReasoning(llms.ReasoningHigh, 0))
		elapsed := time.Since(start)
		require.NoError(t, err)
		assert.LessOrEqual(t, elapsed, 5*time.Second)
		assert.LessOrEqual(t, <-showDone, 5*time.Second)
		assert.Equal(t, int32(1), chats.Load())

		var got map[string]any
		require.NoError(t, json.Unmarshal(chatBody.Load().([]byte), &got))
		assert.Equal(t, "high", got["think"])
		assert.True(t, slices.ContainsFunc(resp.Warnings, func(w llms.Warning) bool {
			return w.Kind == llms.WarningSubstitute && w.Option == "WithReasoning" &&
				w.Asked == "high" && w.Sent == "high" && strings.Contains(w.Reason, "show model")
		}), "%v", resp.Warnings)
	})
}

func TestAHangingShowLeavesHalfTheCallersDeadline(t *testing.T) {
	t.Parallel()

	synctest.Test(t, func(t *testing.T) {
		release := make(chan struct{})
		defer close(release)
		var chats atomic.Int32
		rt := showRoundTripper(func(req *http.Request) (*http.Response, error) {
			_, _ = io.Copy(io.Discard, req.Body)
			if req.URL.Path == "/api/show" {
				select {
				case <-req.Context().Done():
					return nil, req.Context().Err()
				case <-release:
					return showHTTPResponse(http.StatusOK, "application/json", `{}`), nil
				}
			}
			if err := req.Context().Err(); err != nil {
				return nil, err
			}
			chats.Add(1)
			return showHTTPResponse(http.StatusOK, "application/x-ndjson",
				`{"model":"m","message":{"role":"assistant","content":"ok"},"done":true,"done_reason":"stop"}`+"\n"), nil
		})

		llm, err := New(WithServerURL("http://ollama.test"), WithModel("m"),
			WithHTTPClient(&http.Client{Transport: rt}))
		require.NoError(t, err)

		ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
		defer cancel()
		start := time.Now()
		resp, err := llm.GenerateContent(ctx,
			[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")},
			llms.WithReasoning(llms.ReasoningHigh, 0))
		elapsed := time.Since(start)
		require.NoError(t, err)
		assert.NoError(t, ctx.Err())
		assert.LessOrEqual(t, elapsed, time.Second)
		assert.Equal(t, int32(1), chats.Load())
		assert.True(t, slices.ContainsFunc(resp.Warnings, func(w llms.Warning) bool {
			return w.Kind == llms.WarningSubstitute && w.Option == "WithReasoning" &&
				w.Asked == "high" && w.Sent == "high" && strings.Contains(w.Reason, "show model")
		}), "%v", resp.Warnings)
	})
}

func TestACachedShowIsRefreshedAfterAnHour(t *testing.T) {
	t.Parallel()

	synctest.Test(t, func(t *testing.T) {
		var mu sync.Mutex
		showBody := `{"capabilities":["completion","thinking"],"thinking":{"values":[false,"low","high"],"default":"high"}}`
		var shows atomic.Int32
		var chatBody atomic.Value
		rt := showRoundTripper(func(req *http.Request) (*http.Response, error) {
			body, _ := io.ReadAll(req.Body)
			if req.URL.Path == "/api/show" {
				shows.Add(1)
				mu.Lock()
				reply := showBody
				mu.Unlock()
				return showHTTPResponse(http.StatusOK, "application/json", reply), nil
			}
			chatBody.Store(body)
			return showHTTPResponse(http.StatusOK, "application/x-ndjson",
				`{"model":"m","message":{"role":"assistant","content":"ok"},"done":true,"done_reason":"stop"}`+"\n"), nil
		})

		llm, err := New(WithServerURL("http://ollama.test"), WithModel("m"),
			WithHTTPClient(&http.Client{Transport: rt}))
		require.NoError(t, err)

		_, err = ask(t, llm, llms.WithReasoning(llms.ReasoningHigh, 0))
		require.NoError(t, err)
		var got map[string]any
		require.NoError(t, json.Unmarshal(chatBody.Load().([]byte), &got))
		assert.Equal(t, "high", got["think"])
		assert.Equal(t, int32(1), shows.Load())

		time.Sleep(30 * time.Minute)
		_, err = ask(t, llm, llms.WithReasoning(llms.ReasoningHigh, 0))
		require.NoError(t, err)
		assert.Equal(t, int32(1), shows.Load())

		mu.Lock()
		showBody = `{"capabilities":["completion","thinking"],"thinking":{"values":[false,true],"default":true}}`
		mu.Unlock()

		time.Sleep(30 * time.Minute)
		_, err = ask(t, llm, llms.WithReasoning(llms.ReasoningHigh, 0))
		require.NoError(t, err)
		got = nil
		require.NoError(t, json.Unmarshal(chatBody.Load().([]byte), &got))
		assert.Equal(t, true, got["think"])
		assert.Equal(t, int32(2), shows.Load())
	})
}

func TestParallelFirstCallsShareOneShow(t *testing.T) {
	t.Parallel()

	synctest.Test(t, func(t *testing.T) {
		release := make(chan struct{})
		var shows atomic.Int32
		rt := showRoundTripper(func(req *http.Request) (*http.Response, error) {
			_, _ = io.Copy(io.Discard, req.Body)
			if req.URL.Path == "/api/show" {
				shows.Add(1)
				<-release
				return showHTTPResponse(http.StatusOK, "application/json",
					`{"capabilities":["completion","thinking"],"thinking":{"values":[false,"low","high"],"default":"high"}}`), nil
			}
			return showHTTPResponse(http.StatusOK, "application/x-ndjson",
				`{"model":"m","message":{"role":"assistant","content":"ok"},"done":true,"done_reason":"stop"}`+"\n"), nil
		})

		llm, err := New(WithServerURL("http://ollama.test"), WithModel("m"),
			WithHTTPClient(&http.Client{Transport: rt}))
		require.NoError(t, err)

		var wg sync.WaitGroup
		errs := make([]error, 4)
		for i := range errs {
			wg.Add(1)
			go func() {
				defer wg.Done()
				_, errs[i] = ask(t, llm, llms.WithReasoning(llms.ReasoningHigh, 0))
			}()
		}
		synctest.Wait()
		close(release)
		wg.Wait()

		for _, err := range errs {
			require.NoError(t, err)
		}
		assert.Equal(t, int32(1), shows.Load())
	})
}

func TestAFailedShowIsNotRememberedOnceTheModelAppears(t *testing.T) {
	t.Parallel()

	var shows atomic.Int32
	var chatBody atomic.Value
	rt := showRoundTripper(func(req *http.Request) (*http.Response, error) {
		body, _ := io.ReadAll(req.Body)
		if req.URL.Path == "/api/show" {
			if shows.Add(1) == 1 {
				return showHTTPResponse(http.StatusNotFound, "application/json", `{"error":"model not found"}`), nil
			}
			return showHTTPResponse(http.StatusOK, "application/json",
				`{"capabilities":["completion","thinking"],"thinking":{"values":[false,true],"default":true}}`), nil
		}
		chatBody.Store(body)
		return showHTTPResponse(http.StatusOK, "application/x-ndjson",
			`{"model":"m","message":{"role":"assistant","content":"ok"},"done":true,"done_reason":"stop"}`+"\n"), nil
	})

	llm, err := New(WithServerURL("http://ollama.test"), WithModel("m"),
		WithHTTPClient(&http.Client{Transport: rt}))
	require.NoError(t, err)

	resp, err := ask(t, llm, llms.WithReasoning(llms.ReasoningHigh, 0))
	require.NoError(t, err)
	var got map[string]any
	require.NoError(t, json.Unmarshal(chatBody.Load().([]byte), &got))
	assert.Equal(t, "high", got["think"])
	assert.True(t, slices.ContainsFunc(resp.Warnings, func(w llms.Warning) bool {
		return w.Kind == llms.WarningSubstitute && w.Option == "WithReasoning" && strings.Contains(w.Reason, "show model")
	}), "%v", resp.Warnings)

	resp, err = ask(t, llm, llms.WithReasoning(llms.ReasoningHigh, 0))
	require.NoError(t, err)
	got = nil
	require.NoError(t, json.Unmarshal(chatBody.Load().([]byte), &got))
	assert.Equal(t, true, got["think"])
	assert.Equal(t, int32(2), shows.Load())
	assert.Equal(t, []llms.Warning{{
		Kind: llms.WarningSubstitute, Option: "WithReasoning", Model: "m",
		Asked: "high", Sent: "true",
		Reason: "the server lists the think values this model takes and this effort is not among them",
	}}, reasoningWarnings(resp))
}
