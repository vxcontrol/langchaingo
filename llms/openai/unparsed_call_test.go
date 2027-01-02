package openai

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

func TestAToolCallTheVendorLeftInTheTextIsAnErrorAndNotAnAnswer(t *testing.T) {
	t.Parallel()

	const (
		words  = "Verifying the script, then running it."
		markup = `]<]minimax[>[<invoke name="terminal">]<]minimax[>[<input>message>Comparing the file.]<]minimax[>[</message>]<]minimax[>[</invoke>`
	)
	call := `,"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]`
	for _, tc := range []struct {
		name, content, calls, finish string
		options                      []llms.CallOption
		want                         error
	}{
		{"the call in the text", words + markup, "", "stop", []llms.CallOption{lookupTool}, llms.ErrToolCallUnparsed},
		{"a call beside it that came parsed", words + markup, call, "tool_calls", []llms.CallOption{lookupTool}, nil},
		{"an answer the limit cut", words + markup, "", "length", []llms.CallOption{lookupTool}, nil},
		{"no tools to call", words + markup, "", "stop", nil, nil},
		{"the token without a call", "MiniMax writes ]<]minimax[>[ before every tag.", "", "stop", []llms.CallOption{lookupTool}, nil},
	} {
		for _, streams := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s, streams %t", tc.name, streams), func(t *testing.T) {
				t.Parallel()
				text, err := json.Marshal(tc.content)
				require.NoError(t, err)
				server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					message := fmt.Sprintf(`{"role":"assistant","content":%s%s}`, text, tc.calls)
					if !streams {
						w.Header().Set("Content-Type", "application/json")
						_, _ = fmt.Fprintf(w, `{"choices":[{"index":0,"message":%s,"finish_reason":%q}]}`, message, tc.finish)
						return
					}
					w.Header().Set("Content-Type", "text/event-stream")
					_, _ = fmt.Fprintf(w, "data: {\"choices\":[{\"index\":0,\"delta\":%s,\"finish_reason\":%q}]}\n\n", message, tc.finish)
					_, _ = io.WriteString(w, "data: [DONE]\n\n")
				}))
				t.Cleanup(server.Close)
				model, err := New(WithBaseURL(server.URL), WithToken("test"), WithModel("MiniMax-M3"))
				require.NoError(t, err)
				options := tc.options
				if streams {
					options = append(options[:len(options):len(options)],
						llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil }))
				}

				resp, err := model.GenerateContent(t.Context(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "check it")}, options...)

				require.ErrorIs(t, err, tc.want)
				require.Len(t, resp.Choices, 1)
				assert.Equal(t, tc.content, resp.Choices[0].Content)
			})
		}
	}
}
