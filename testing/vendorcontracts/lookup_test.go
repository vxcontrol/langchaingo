package vendorcontracts

import (
	"context"
	"io"
	"net/http"
	"os"
	"os/exec"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
)

const lookupLimit = 6 * time.Second

type lookupCase struct {
	door, host, model, record string
}

func lookupCases() []lookupCase {
	return []lookupCase{
		{"anthropic", hostAnthropic, "claude-opus-9", `{"type":"model","id":"claude-opus-9","display_name":"Claude Opus 9",` +
			`"created_at":"2027-01-01T00:00:00Z","max_input_tokens":1000000,"max_tokens":128000,"capabilities":{` +
			`"effort":{"supported":true,"low":{"supported":true},"medium":{"supported":false},"high":{"supported":false},` +
			`"max":{"supported":false},"xhigh":{"supported":false}},"structured_outputs":{"supported":true},` +
			`"thinking":{"supported":true,"types":{"adaptive":{"supported":true},"enabled":{"supported":false},` +
			`"disabled":{"supported":false},"between_tools":{"supported":false}}}}}`},
		{"openai", hostXAI, "grok-9", `{"id":"grok-9","object":"model","created":1,"owned_by":"xai",` +
			`"capabilities":{"reasoning_effort":["low"],"default_reasoning_effort":"low"}}`},
		{"openai", hostMoonshot, "kimi-k9", `{"object":"list","data":[{"id":"kimi-k9","object":"model","created":1,` +
			`"owned_by":"moonshot","context_length":1048576,"supports_reasoning":false}]}`},
		{"openai", hostMistral, "mistral-ember-9", `{"id":"mistral-ember-9","object":"model","created":1,"owned_by":"mistralai",` +
			`"capabilities":{"completion_chat":true,"function_calling":true,"reasoning":true}}`},
		{"googleai", hostGemini, "gemini-9-xenon", `{"name":"models/gemini-9-xenon","version":"001","displayName":"Gemini 9 Xenon",` +
			`"inputTokenLimit":1048576,"outputTokenLimit":65536,"supportedGenerationMethods":["generateContent"],"thinking":true}`},
	}
}

type reply struct {
	status int
	body   string
}

func (r reply) serve(req *http.Request) (*http.Response, error) {
	return &http.Response{
		StatusCode: r.status, Status: http.StatusText(r.status), Proto: "HTTP/1.1", ProtoMajor: 1, ProtoMinor: 1,
		Header: http.Header{"Content-Type": {"application/json"}}, Body: io.NopCloser(strings.NewReader(r.body)),
		ContentLength: int64(len(r.body)), Request: req,
	}, nil
}

func hang(req *http.Request) (*http.Response, error) { //nolint:unparam // the signature of wire.models
	<-req.Context().Done()
	return nil, req.Context().Err()
}

func hello() []llms.MessageContent {
	return []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}
}

func TestAVendorThatCannotSayWhatAModelTakesNeitherFailsNorDelaysACall(t *testing.T) {
	t.Parallel()

	failures := map[string]func(*http.Request) (*http.Response, error){
		"401":            reply{http.StatusUnauthorized, `{"error":{"type":"authentication_error","message":"invalid key"}}`}.serve,
		"404":            reply{http.StatusNotFound, `{"error":{"type":"not_found_error","message":"no such model"}}`}.serve,
		"429":            reply{http.StatusTooManyRequests, `{"error":{"type":"rate_limit_error","message":"slow down"}}`}.serve,
		"500":            reply{http.StatusInternalServerError, `oops`}.serve,
		"a page":         reply{http.StatusOK, `<!doctype html><html><body>sign in</body></html>`}.serve,
		"another object": reply{http.StatusOK, `{"object":"list","data":"none","capabilities":"many","thinking":"maybe"}`}.serve,
		"an empty body":  reply{http.StatusOK, ``}.serve,
		"silence":        hang,
	}
	for _, tc := range lookupCases() {
		for name, models := range failures {
			s := named(tc.door, tc.host, tc.model)
			t.Run(s.name()+"/"+name, func(t *testing.T) {
				t.Parallel()

				unasked, err := s.call(ask{effort: llms.ReasoningHigh}, false)
				require.NoError(t, err)
				require.NoError(t, unasked.err)

				w := s.wire("")
				w.models = models
				model, err := openDoor(tc.door, tc.host, tc.model, w)
				require.NoError(t, err)
				for call := range 3 {
					started := time.Now()
					response, err := model.GenerateContent(context.Background(), hello(), llms.WithReasoning(llms.ReasoningHigh, 0))
					took := time.Since(started)
					require.NoError(t, err, "%s answering %s, call %d", s.name(), name, call)
					require.NotEmpty(t, response.Choices)
					if took > lookupLimit {
						t.Errorf("%s answering %s: call %d took %s, want under %s", s.name(), name, call, took, lookupLimit)
					}
				}
				if asked := len(w.lookedUp()); asked > 1 {
					t.Errorf("%s answering %s: three calls asked %d times, want once an hour", s.name(), name, asked)
				}
				sent := w.requests()
				require.Len(t, sent, 3)
				want := thinkingFields(unasked.sent[0].body)
				if got := thinkingFields(sent[0].body); got != want {
					t.Errorf("%s answering %s: want the tables' request %s, got %s", s.name(), name, want, got)
				}
			})
		}
	}
}

func TestAHangingModelEndpointLeavesTimeForTheCall(t *testing.T) {
	t.Parallel()

	for _, tc := range lookupCases() {
		s := named(tc.door, tc.host, tc.model)
		t.Run(s.name(), func(t *testing.T) {
			t.Parallel()

			w := s.wire("")
			w.models = hang
			model, err := openDoor(tc.door, tc.host, tc.model, w)
			require.NoError(t, err)
			ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
			defer cancel()
			if _, err = model.GenerateContent(ctx, hello(), llms.WithReasoning(llms.ReasoningHigh, 0)); err != nil {
				t.Errorf("%s: want an answer within the caller's two seconds, got %v", s.name(), err)
			}
		})
	}
}

const childDoor = "VENDORCONTRACTS_NULL_RECORD"

// A panic on the goroutine that asks the vendor ends the whole program, so each
// door answers for itself in a child process.
func TestANullModelRecordDoesNotTakeTheProcessDown(t *testing.T) {
	t.Parallel()

	for _, tc := range lookupCases() {
		s := named(tc.door, tc.host, tc.model)
		if child := os.Getenv(childDoor); child != "" {
			if child == s.name() {
				w := s.wire("")
				w.models = reply{http.StatusOK, `null`}.serve
				model, err := openDoor(tc.door, tc.host, tc.model, w)
				require.NoError(t, err)
				_, err = model.GenerateContent(context.Background(), hello(), llms.WithReasoning(llms.ReasoningHigh, 0))
				require.NoError(t, err)
			}
			continue
		}
		t.Run(s.name(), func(t *testing.T) {
			t.Parallel()

			child := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^"+parentName(t)+"$", "-test.count=1") //nolint:gosec // the test runs itself
			child.Env = append(os.Environ(), childDoor+"="+s.name())
			if out, err := child.CombinedOutput(); err != nil {
				t.Errorf("%s: the model endpoint answered null; want the tables' request, got %v:\n%s", s.name(), err, firstLines(out, 24))
			}
		})
	}
}

func parentName(t *testing.T) string {
	t.Helper()
	name, _, _ := strings.Cut(t.Name(), "/")
	return name
}

func firstLines(out []byte, most int) string {
	lines := strings.SplitN(string(out), "\n", most+1)
	return strings.Join(lines[:min(most, len(lines))], "\n")
}

func TestManyFirstCallsAskAboutAModelOnce(t *testing.T) {
	t.Parallel()

	for _, tc := range lookupCases() {
		s := named(tc.door, tc.host, tc.model)
		t.Run(s.name(), func(t *testing.T) {
			t.Parallel()

			var asked atomic.Int32
			w := s.wire("")
			w.models = func(req *http.Request) (*http.Response, error) {
				asked.Add(1)
				time.Sleep(50 * time.Millisecond)
				return reply{http.StatusOK, tc.record}.serve(req)
			}
			model, err := openDoor(tc.door, tc.host, tc.model, w)
			require.NoError(t, err)

			const callers = 48
			var group sync.WaitGroup
			failed := make([]error, callers)
			for i := range callers {
				group.Go(func() {
					_, failed[i] = model.GenerateContent(context.Background(), hello(), llms.WithReasoning(llms.ReasoningHigh, 0))
				})
			}
			group.Wait()

			for _, err := range failed {
				require.NoError(t, err)
			}
			if got := asked.Load(); got != 1 {
				t.Errorf("%s: %d first calls asked %d times, want once", s.name(), callers, got)
			}
			sent := w.requests()
			require.Len(t, sent, callers)
			for _, e := range sent {
				if !reflect.DeepEqual(e.body, sent[0].body) {
					t.Fatalf("%s: callers sent different requests:\n\t%s\n\t%s", s.name(), sent[0].raw, e.raw)
				}
			}
		})
	}
}

func TestWhatTheVendorReportsDecidesBeforeTheInheritedRow(t *testing.T) {
	t.Parallel()

	want := map[string]string{
		"claude-opus-9":   "output_config.effort=low",
		"grok-9":          "reasoning_effort=low",
		"kimi-k9":         "",
		"mistral-ember-9": "reasoning_effort=high",
		"gemini-9-xenon":  "",
	}
	for _, tc := range lookupCases() {
		s := named(tc.door, tc.host, tc.model)
		t.Run(s.name(), func(t *testing.T) {
			t.Parallel()

			w := s.wire("")
			w.models = reply{http.StatusOK, tc.record}.serve
			model, err := openDoor(tc.door, tc.host, tc.model, w)
			require.NoError(t, err)
			response, err := model.GenerateContent(context.Background(), hello(), llms.WithReasoning(llms.ReasoningHigh, 0))
			require.NoError(t, err)

			got := ""
			if path, level := effortOnWire(w.requests()[0].body); path != "" {
				got = path + "=" + level
			}
			if got != want[tc.model] {
				t.Errorf("%s reporting %s: want effort %q, got %q", s.name(), tc.record, want[tc.model], got)
			}
			if !strings.HasSuffix(want[tc.model], "=high") {
				o := outcome{warnings: response.Warnings}
				if !o.warned("WithReasoning") {
					t.Errorf("%s: want a warning that high did not go out, got %v", s.name(), response.Warnings)
				}
			}
		})
	}
}
