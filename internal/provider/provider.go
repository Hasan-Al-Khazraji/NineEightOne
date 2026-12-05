package provider

import (
	"context"

	"github.com/Hasan-Al-Khazraji/NineEightOne/internal/session"
	"google.golang.org/genai"
)

// StreamEventKind classifies incremental events emitted while a model turn streams.
type StreamEventKind int

const (
	EventThoughtDelta StreamEventKind = iota
	EventTextDelta
	EventFunctionCall
)

// StreamEvent is delivered synchronously to callers as Gemini streams response chunks.
type StreamEvent struct {
	Kind         StreamEventKind
	Text         string
	FunctionCall *genai.FunctionCall
}

// GenerateRequest carries the full stateless conversation history and per-turn config.
type GenerateRequest struct {
	Model             string
	SystemInstruction string
	Contents          []*genai.Content
	Tools             []*genai.Tool
	IncludeThoughts   bool
	ThinkingBudget    *int32
	ThinkingLevel     genai.ThinkingLevel
}

// GenerateResult holds the complete reassembled model turn and its billing/cache telemetry.
type GenerateResult struct {
	Content   *genai.Content
	Usage     *session.Usage
	LatencyMs int64
}

// Provider abstracts the stateless LLM streaming wire transport behind a narrow interface.
type Provider interface {
	GenerateStream(ctx context.Context, req GenerateRequest, onEvent func(StreamEvent)) (*GenerateResult, error)
}
