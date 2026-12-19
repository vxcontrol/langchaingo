package vendorcontracts

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/aws/protocol/eventstream"
	"github.com/aws/aws-sdk-go-v2/credentials"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/anthropic"
	"github.com/vxcontrol/langchaingo/llms/bedrock"
	"github.com/vxcontrol/langchaingo/llms/googleai"
	"github.com/vxcontrol/langchaingo/llms/googleai/vertex"
	"github.com/vxcontrol/langchaingo/llms/ollama"
	"github.com/vxcontrol/langchaingo/llms/openai"
)

const (
	answerText    = `{"answer":"ok"}`
	thoughtText   = "weighed the two options"
	thoughtSeal   = "c2VhbGVkLXRob3VnaHQ="
	toolName      = "lookup"
	toolArguments = `{"city":"Oslo"}`
	toolCallID    = "call12345"

	headerTurn  = "X-Stand-In-Turn"
	headerShape = "X-Stand-In-Shape"
	headerShow  = "X-Stand-In-Show"
)

// What every answer of the stand-in cost. The cache counts are parts of the input,
// the thinking is a part of the output; each vendor says so in fields of its own.
const (
	spentInput, spentCacheRead, spentCacheWrite = 1050, 900, 50
	spentOutput, spentThinking                  = 20, 5
)

type exchange struct {
	host, path, api string
	body            map[string]any
	raw             string
}

type wire struct {
	turn    string
	shape   string
	show    string
	models  func(*http.Request) (*http.Response, error)
	refuses func(*http.Request) (*http.Response, error)

	mu      sync.Mutex
	sent    []exchange
	lookups []string
}

// inProcess is a listener over in-memory connections: tens of thousands of calls
// on real sockets would use up the machine's ports.
type inProcess struct {
	conns chan net.Conn
}

func (l *inProcess) Accept() (net.Conn, error) { return <-l.conns, nil }
func (l *inProcess) Close() error              { return nil }
func (l *inProcess) Addr() net.Addr            { return &net.UnixAddr{Name: "stand-in", Net: "pipe"} }

func (l *inProcess) dial(ctx context.Context, _, _ string) (net.Conn, error) {
	client, server := net.Pipe()
	select {
	case l.conns <- server:
		return client, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

var localTransport = sync.OnceValue(func() *http.Transport { //nolint:gochecknoglobals // one stand-in serves the package
	listener := &inProcess{conns: make(chan net.Conn)}
	server := &http.Server{Handler: http.HandlerFunc(answer), ReadHeaderTimeout: time.Minute}
	go func() { _ = server.Serve(listener) }()
	return &http.Transport{MaxIdleConns: 64, MaxIdleConnsPerHost: 64, DialContext: listener.dial}
})

func apiOf(path string) string {
	switch {
	case strings.HasSuffix(path, "/chat/completions"):
		return "chat"
	case strings.HasSuffix(path, "/responses"):
		return "responses"
	case strings.HasSuffix(path, "/messages"):
		return "messages"
	case strings.Contains(path, "enerateContent"):
		return "generateContent"
	case strings.HasSuffix(path, "/converse"), strings.HasSuffix(path, "/converse-stream"):
		return "converse"
	case strings.HasSuffix(path, "/api/chat"):
		return "ollama"
	}
	return ""
}

func (w *wire) RoundTrip(req *http.Request) (*http.Response, error) {
	var raw []byte
	if req.Body != nil {
		var err error
		if raw, err = io.ReadAll(req.Body); err != nil {
			return nil, err
		}
		_ = req.Body.Close()
	}
	api := apiOf(req.URL.Path)
	w.mu.Lock()
	if api == "" {
		w.lookups = append(w.lookups, req.Method+" "+req.URL.Host+req.URL.Path)
	} else {
		body := make(map[string]any)
		if err := json.Unmarshal(raw, &body); err != nil {
			w.mu.Unlock()
			return nil, fmt.Errorf("the door sent a body that is not a JSON object: %w", err)
		}
		w.sent = append(w.sent, exchange{
			host: req.URL.Host, path: req.URL.Path, api: api, body: body, raw: string(raw),
		})
	}
	w.mu.Unlock()
	if api == "" && w.models != nil && !strings.HasSuffix(req.URL.Path, "/api/show") {
		return w.models(req)
	}

	if api != "" && w.refuses != nil {
		return w.refuses(req)
	}

	out := req.Clone(req.Context())
	out.URL.Scheme = "http"
	out.Body = io.NopCloser(bytes.NewReader(raw))
	out.ContentLength = int64(len(raw))
	out.Header.Set(headerTurn, w.turn)
	out.Header.Set(headerShape, w.shape)
	out.Header.Set(headerShow, w.show)
	return localTransport().RoundTrip(out)
}

func (w *wire) requests() []exchange {
	w.mu.Lock()
	defer w.mu.Unlock()
	return append([]exchange(nil), w.sent...)
}

func (w *wire) lookedUp() []string {
	w.mu.Lock()
	defer w.mu.Unlock()
	return append([]string(nil), w.lookups...)
}

func baseURL(host string) string {
	name, _, _ := strings.Cut(host, "/")
	if _, _, err := net.SplitHostPort(name); err == nil {
		return "http://" + host
	}
	return "https://" + host
}

func openDoor(door, host, model string, w *wire) (llms.Model, error) {
	client := &http.Client{Transport: w}
	ctx := context.Background()
	switch door {
	case "openai":
		return openai.New(openai.WithToken("unit-test-key"), openai.WithModel(model), openai.WithBaseURL(baseURL(host)),
			openai.WithHTTPClient(client), openai.WithPreserveReasoningContent())
	case "anthropic":
		return anthropic.New(anthropic.WithToken("unit-test-key"), anthropic.WithModel(model),
			anthropic.WithBaseURL(baseURL(host)), anthropic.WithHTTPClient(client))
	case "googleai":
		return googleai.New(ctx, googleai.WithAPIKey("unit-test-key"), googleai.WithDefaultModel(model),
			googleai.WithEndpoint(baseURL(host)), googleai.WithHTTPClient(client))
	case "vertex":
		return vertex.New(ctx, googleai.WithCloudProject("unit-test"), googleai.WithCloudLocation("global"),
			googleai.WithDefaultModel(model), googleai.WithHTTPClient(client))
	case "bedrock":
		runtime := bedrockruntime.New(bedrockruntime.Options{
			Region:      "us-east-1",
			Credentials: credentials.NewStaticCredentialsProvider("unit", "test", ""),
			HTTPClient:  client,
			Retryer:     aws.NopRetryer{},
		})
		return bedrock.New(bedrock.WithClient(runtime), bedrock.WithModel(model), bedrock.WithConverseAPI())
	case "ollama":
		return ollama.New(ollama.WithServerURL(baseURL(host)), ollama.WithHTTPClient(client),
			ollama.WithModel(model), ollama.WithAPIKey("unit-test-key"))
	}
	return nil, errors.New("unknown door " + door)
}

func answer(w http.ResponseWriter, r *http.Request) {
	raw, _ := io.ReadAll(r.Body)
	var body struct {
		Stream   bool             `json:"stream"`
		Model    string           `json:"model"`
		Messages []map[string]any `json:"messages"`
	}
	_ = json.Unmarshal(raw, &body)
	callsTool := r.Header.Get(headerTurn) == "tool-call"

	switch api := apiOf(r.URL.Path); api {
	case "chat":
		if i := unexplainedToolTurn(body.Model, body.Messages); i >= 0 {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = fmt.Fprintf(w, `{"error":{"type":"invalid_request_error","message":"thinking is enabled but `+
				`reasoning_content is missing in assistant tool call message at index %d"}}`, i)
			return
		}
		answerChat(w, body.Stream, callsTool, r.Header.Get(headerShape))
	case "responses":
		answerResponses(w, body.Stream, callsTool)
	case "messages":
		answerMessages(w, body.Stream, callsTool)
	case "generateContent":
		answerGemini(w, strings.Contains(r.URL.Path, "streamGenerateContent"), callsTool)
	case "converse":
		answerConverse(w, strings.HasSuffix(r.URL.Path, "-stream"), callsTool)
	case "ollama":
		answerOllama(w, body.Stream, callsTool)
	default:
		if strings.HasSuffix(r.URL.Path, "/api/show") {
			writeJSON(w, object{
				"capabilities": []string{"completion", "tools", "thinking"}, "details": object{}, "model_info": object{},
				"thinking": json.RawMessage(r.Header.Get(headerShow)),
			})
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusNotFound)
		_, _ = io.WriteString(w, `{"error":{"message":"not found","type":"not_found_error","code":404}}`)
	}
}

// unexplainedToolTurn finds the turn for which Moonshot and Model Studio refuse a
// Kimi request: one that calls a tool with no reasoning_content, or an empty one.
func unexplainedToolTurn(model string, messages []map[string]any) int {
	if !strings.Contains(model, "kimi") {
		return -1
	}
	return slices.IndexFunc(messages, func(m map[string]any) bool {
		thought, _ := m["reasoning_content"].(string)
		return m["tool_calls"] != nil && thought == ""
	})
}

func jsonText(value any) string {
	raw, err := json.Marshal(value)
	if err != nil {
		panic(err)
	}
	return string(raw)
}

type object = map[string]any

func writeJSON(w http.ResponseWriter, value any) {
	w.Header().Set("Content-Type", "application/json")
	_, _ = io.WriteString(w, jsonText(value))
}

func writeEvents(w http.ResponseWriter, named bool, events ...object) {
	w.Header().Set("Content-Type", "text/event-stream")
	for _, event := range events {
		if named {
			fmt.Fprintf(w, "event: %s\n", event["type"])
		}
		fmt.Fprintf(w, "data: %s\n\n", jsonText(event))
	}
}

func answerChat(w http.ResponseWriter, stream, callsTool bool, shape string) {
	call := object{
		"id": toolCallID, "type": "function", "index": 0,
		"function": object{"name": toolName, "arguments": toolArguments},
	}
	message := object{"role": "assistant", "content": answerText}
	finish := "stop"
	if callsTool {
		finish = "tool_calls"
		message = object{"role": "assistant", "content": "", "tool_calls": []object{call}}
		if strings.Contains(shape, "content[].thinking") {
			message["content"] = []object{{"type": "thinking", "thinking": []object{{"type": "text", "text": thoughtText}}}}
		} else {
			message["reasoning_content"] = thoughtText
		}
	}
	usage := object{
		"prompt_tokens": spentInput, "completion_tokens": spentOutput, "total_tokens": spentInput + spentOutput,
		"prompt_tokens_details":     object{"cached_tokens": spentCacheRead, "cache_write_tokens": spentCacheWrite},
		"completion_tokens_details": object{"reasoning_tokens": spentThinking},
	}
	if !stream {
		writeJSON(w, object{
			"id": "x", "object": "chat.completion", "created": 1, "model": "m", "usage": usage,
			"choices": []object{{"index": 0, "finish_reason": finish, "message": message}},
		})
		return
	}
	chunk := func(delta object, finish any) object {
		return object{
			"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m",
			"choices": []object{{"index": 0, "delta": delta, "finish_reason": finish}},
		}
	}
	last := chunk(object{}, finish)
	last["usage"] = usage
	writeEvents(w, false, chunk(message, nil), last)
	_, _ = io.WriteString(w, "data: [DONE]\n\n")
}

func answerResponses(w http.ResponseWriter, stream, callsTool bool) {
	items := []object{{
		"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
		"content": []object{{"type": "output_text", "text": answerText, "annotations": []any{}}},
	}}
	if callsTool {
		items = []object{
			{
				"type": "reasoning", "id": "rs_1", "encrypted_content": thoughtSeal,
				"summary": []object{{"type": "summary_text", "text": thoughtText}},
			},
			{
				"type": "function_call", "id": "fc_1", "call_id": toolCallID, "status": "completed",
				"name": toolName, "arguments": toolArguments,
			},
		}
	}
	response := object{
		"id": "resp_1", "object": "response", "created_at": 1, "status": "completed", "model": "m", "output": items,
		"usage": object{
			"input_tokens": spentInput, "output_tokens": spentOutput, "total_tokens": spentInput + spentOutput,
			"input_tokens_details":  object{"cached_tokens": spentCacheRead, "cache_write_tokens": spentCacheWrite},
			"output_tokens_details": object{"reasoning_tokens": spentThinking},
		},
	}
	if !stream {
		writeJSON(w, response)
		return
	}
	events := []object{{"type": "response.created", "response": object{"id": "resp_1", "status": "in_progress"}}}
	for i, item := range items {
		events = append(events, object{"type": "response.output_item.added", "output_index": i, "item": item})
		switch item["type"] {
		case "message":
			events = append(events, object{
				"type": "response.output_text.delta", "output_index": i, "content_index": 0, "item_id": "msg_1", "delta": answerText,
			})
		case "function_call":
			events = append(events, object{
				"type": "response.function_call_arguments.delta", "output_index": i, "item_id": "fc_1", "delta": toolArguments,
			})
		}
		events = append(events, object{"type": "response.output_item.done", "output_index": i, "item": item})
	}
	events = append(events, object{"type": "response.completed", "response": response})
	for i := range events {
		events[i]["sequence_number"] = i
	}
	writeEvents(w, true, events...)
}

func answerMessages(w http.ResponseWriter, stream, callsTool bool) {
	content, stop := []object{{"type": "text", "text": answerText}}, "end_turn"
	if callsTool {
		stop = "tool_use"
		content = []object{
			{"type": "thinking", "thinking": thoughtText, "signature": thoughtSeal},
			{"type": "tool_use", "id": toolCallID, "name": toolName, "input": object{"city": "Oslo"}},
		}
	}
	usage := object{
		"input_tokens":            spentInput - spentCacheRead - spentCacheWrite,
		"cache_read_input_tokens": spentCacheRead, "cache_creation_input_tokens": spentCacheWrite,
		"output_tokens": spentOutput, "output_tokens_details": object{"thinking_tokens": spentThinking},
	}
	if !stream {
		writeJSON(w, object{
			"id": "msg_1", "type": "message", "role": "assistant", "model": "m",
			"content": content, "stop_reason": stop, "usage": usage,
		})
		return
	}
	events := []object{{"type": "message_start", "message": object{
		"id": "msg_1", "type": "message", "role": "assistant", "model": "m", "content": []any{}, "usage": usage,
	}}}
	for i, block := range content {
		events = append(events, messagesBlock(i, block)...)
	}
	events = append(events,
		object{"type": "message_delta", "delta": object{"stop_reason": stop}, "usage": object{"output_tokens": spentOutput}},
		object{"type": "message_stop"})
	writeEvents(w, true, events...)
}

func messagesBlock(index int, block object) []object {
	start, deltas := object{"type": "text", "text": ""}, []object{{"type": "text_delta", "text": block["text"]}}
	switch block["type"] {
	case "thinking":
		start = object{"type": "thinking", "thinking": "", "signature": ""}
		deltas = []object{
			{"type": "thinking_delta", "thinking": block["thinking"]},
			{"type": "signature_delta", "signature": block["signature"]},
		}
	case "tool_use":
		start = object{"type": "tool_use", "id": block["id"], "name": block["name"], "input": object{}}
		deltas = []object{{"type": "input_json_delta", "partial_json": toolArguments}}
	}
	events := []object{{"type": "content_block_start", "index": index, "content_block": start}}
	for _, delta := range deltas {
		events = append(events, object{"type": "content_block_delta", "index": index, "delta": delta})
	}
	return append(events, object{"type": "content_block_stop", "index": index})
}

func answerGemini(w http.ResponseWriter, stream, callsTool bool) {
	parts := []object{{"text": answerText}}
	if callsTool {
		parts = []object{
			{"text": thoughtText, "thought": true},
			{
				"functionCall":     object{"id": toolCallID, "name": toolName, "args": object{"city": "Oslo"}},
				"thoughtSignature": thoughtSeal,
			},
		}
	}
	response := object{
		"candidates": []object{{"content": object{"role": "model", "parts": parts}, "finishReason": "STOP"}},
		"usageMetadata": object{
			"promptTokenCount": spentInput, "cachedContentTokenCount": spentCacheRead,
			"candidatesTokenCount": spentOutput - spentThinking, "thoughtsTokenCount": spentThinking,
			"totalTokenCount": spentInput + spentOutput,
		},
	}
	if stream {
		writeEvents(w, false, response)
		return
	}
	writeJSON(w, response)
}

func answerConverse(w http.ResponseWriter, stream, callsTool bool) {
	usage := object{
		"inputTokens":          spentInput - spentCacheRead - spentCacheWrite,
		"cacheReadInputTokens": spentCacheRead, "cacheWriteInputTokens": spentCacheWrite,
		"outputTokens": spentOutput, "totalTokens": spentInput + spentOutput,
	}
	if !stream {
		content, stop := []object{{"text": answerText}}, "end_turn"
		if callsTool {
			stop = "tool_use"
			content = []object{
				{"reasoningContent": object{"reasoningText": object{"text": thoughtText, "signature": thoughtSeal}}},
				{"toolUse": object{"toolUseId": toolCallID, "name": toolName, "input": object{"city": "Oslo"}}},
			}
		}
		writeJSON(w, object{
			"output": object{"message": object{"role": "assistant", "content": content}}, "stopReason": stop,
			"usage": usage, "metrics": object{"latencyMs": 1},
		})
		return
	}

	type event struct {
		name    string
		payload object
	}
	delta := func(index int, value object) event {
		return event{"contentBlockDelta", object{"contentBlockIndex": index, "delta": value}}
	}
	stopBlock := func(index int) event {
		return event{"contentBlockStop", object{"contentBlockIndex": index}}
	}
	stop, answered := "end_turn", []event{delta(0, object{"text": answerText}), stopBlock(0)}
	if callsTool {
		stop = "tool_use"
		answered = []event{
			delta(0, object{"reasoningContent": object{"text": thoughtText}}),
			delta(0, object{"reasoningContent": object{"signature": thoughtSeal}}), stopBlock(0),
			{"contentBlockStart", object{
				"contentBlockIndex": 1, "start": object{"toolUse": object{"toolUseId": toolCallID, "name": toolName}},
			}},
			delta(1, object{"toolUse": object{"input": toolArguments}}), stopBlock(1),
		}
	}
	events := slices.Concat([]event{{"messageStart", object{"role": "assistant"}}}, answered, []event{
		{"messageStop", object{"stopReason": stop}},
		{"metadata", object{"usage": usage, "metrics": object{"latencyMs": 1}}},
	})

	w.Header().Set("Content-Type", "application/vnd.amazon.eventstream")
	encoder := eventstream.NewEncoder()
	for _, e := range events {
		_ = encoder.Encode(w, eventstream.Message{
			Headers: eventstream.Headers{
				{Name: ":message-type", Value: eventstream.StringValue("event")},
				{Name: ":event-type", Value: eventstream.StringValue(e.name)},
				{Name: ":content-type", Value: eventstream.StringValue("application/json")},
			},
			Payload: []byte(jsonText(e.payload)),
		})
	}
}

func answerOllama(w http.ResponseWriter, stream, callsTool bool) {
	message := object{"role": "assistant", "content": answerText}
	if callsTool {
		message = object{
			"role": "assistant", "content": "", "thinking": thoughtText,
			"tool_calls": []object{{"function": object{"name": toolName, "arguments": object{"city": "Oslo"}}}},
		}
	}
	line := func(message object, done bool) object {
		out := object{"model": "m", "created_at": "2026-01-01T00:00:00Z", "message": message, "done": done}
		if done {
			out["done_reason"], out["prompt_eval_count"], out["eval_count"] = "stop", spentInput, spentOutput
			out["prompt_eval_cached_count"] = spentCacheRead
		}
		return out
	}
	w.Header().Set("Content-Type", "application/x-ndjson")
	if !stream {
		_, _ = io.WriteString(w, jsonText(line(message, true))+"\n")
		return
	}
	_, _ = io.WriteString(w, jsonText(line(message, false))+"\n"+
		jsonText(line(object{"role": "assistant", "content": ""}, true))+"\n")
}
