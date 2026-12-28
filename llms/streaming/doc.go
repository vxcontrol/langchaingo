// Package streaming provides a streaming interface for LLMs.
//
// This package implements utilities for handling streaming responses from language models,
// allowing for real-time processing of generated content. It supports five types of chunks:
// text chunks for regular content, reasoning chunks for step-by-step thinking processes,
// tool call chunks for function/tool invocations, none chunks as a placeholder,
// and done chunks to signal the end of a streaming session.
//
// The streaming interface uses a callback-based approach where each chunk is processed
// as it arrives, enabling applications to display partial results and interactive responses.
// This is particularly useful for long-form content generation, reasoning steps visualization,
// and tool-using agents.
//
// Basic usage involves registering a callback function that handles chunks as they arrive:
//
//	streamingFunc := func(ctx context.Context, chunk streaming.Chunk) error {
//		switch chunk.Type {
//		case streaming.ChunkTypeNone:
//			// It's not expected to receive this chunk type
//			// but it's not an error to receive it
//			return nil
//		case streaming.ChunkTypeText:
//			// Process text content
//			fmt.Print(chunk.Content)
//		case streaming.ChunkTypeReasoning:
//			// Process reasoning/thinking content
//			fmt.Print(chunk.Reasoning.Content)
//		case streaming.ChunkTypeToolCall:
//			// A piece of a tool call: calls maps an ID to the call collected so far
//			call := calls[chunk.ToolCall.ID]
//			streaming.AppendToolCall(chunk.ToolCall, &call)
//			calls[chunk.ToolCall.ID] = call
//		case streaming.ChunkTypeDone:
//			// No more chunks come, after a whole answer and after a broken one
//			fmt.Println("Streaming is done")
//		}
//		return nil
//	}
//
// The callback function can be passed to LLM implementations that support streaming.
//
// A tool call comes in pieces from some vendors (Claude, DeepSeek, Qwen) and whole from others
// (GPT, Gemini); every piece carries the ID and the name, and the arguments parse only when all
// of them arrived. GPT sends no text of its thinking unless the request asks for a summary.
//
// The done chunk ends every stream, one that failed or was cancelled too: whether the answer is
// whole says the error GenerateContent returns, not the chunk.
package streaming
