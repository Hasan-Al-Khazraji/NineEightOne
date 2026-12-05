package provider

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"maps"
	"net/url"
	"os"
	"strings"
	"time"

	"github.com/Hasan-Al-Khazraji/NineEightOne/internal/session"
	"google.golang.org/genai"
)

// GeminiConfig configures official Google developer API authentication (ADR-001).
// Consumer OAuth tokens and local proxy shims are intentionally unsupported.
type GeminiConfig struct {
	APIKey      string
	UseVertexAI bool
	Project     string
	Location    string
}

// GeminiProvider implements Provider over Google's official stateless GenerateContentStream API.
type GeminiProvider struct {
	client  *genai.Client
	backend genai.Backend
}

// NewGeminiProvider initializes a Gemini client strictly against official Google developer APIs:
//   - AI Studio via GEMINI_API_KEY (or GOOGLE_API_KEY) -> generativelanguage.googleapis.com
//   - Vertex AI via GCP ADC + GOOGLE_CLOUD_PROJECT + GOOGLE_CLOUD_LOCATION -> *-aiplatform.googleapis.com
func NewGeminiProvider(ctx context.Context, cfg GeminiConfig) (*GeminiProvider, error) {
	if err := validateNoUnofficialBaseURLOverrides(); err != nil {
		return nil, err
	}

	useVertex := cfg.UseVertexAI || isTruthyEnv("GOOGLE_GENAI_USE_VERTEXAI")

	var clientCfg *genai.ClientConfig
	if useVertex {
		project := firstNonEmpty(cfg.Project, os.Getenv("GOOGLE_CLOUD_PROJECT"))
		location := firstNonEmpty(cfg.Location, os.Getenv("GOOGLE_CLOUD_LOCATION"), os.Getenv("GOOGLE_CLOUD_REGION"))
		if project == "" || location == "" {
			return nil, errors.New("vertex AI requires GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION (with GCP ADC)")
		}
		clientCfg = &genai.ClientConfig{
			Backend:  genai.BackendVertexAI,
			Project:  project,
			Location: location,
		}
	} else {
		apiKey := firstNonEmpty(cfg.APIKey, os.Getenv("GEMINI_API_KEY"), os.Getenv("GOOGLE_API_KEY"))
		if apiKey == "" {
			return nil, errors.New("missing GEMINI_API_KEY (set GEMINI_API_KEY for AI Studio, or pass --vertex with GOOGLE_CLOUD_PROJECT & GOOGLE_CLOUD_LOCATION)")
		}
		clientCfg = &genai.ClientConfig{
			Backend: genai.BackendGeminiAPI,
			APIKey:  apiKey,
		}
	}

	client, err := genai.NewClient(ctx, clientCfg)
	if err != nil {
		return nil, fmt.Errorf("initialize google genai client: %w", err)
	}
	return &GeminiProvider{
		client:  client,
		backend: clientCfg.Backend,
	}, nil
}

// BackendName returns a human-readable backend label ("AI Studio" or "Vertex AI").
func (p *GeminiProvider) BackendName() string {
	if p.backend == genai.BackendVertexAI {
		return "Vertex AI"
	}
	return "AI Studio"
}

// GenerateStream sends the stateless conversation slice via GenerateContentStream, emits live
// stream deltas via onEvent, and returns the faithfully reassembled model Content (preserving
// Thought and ThoughtSignature parts verbatim).
func (p *GeminiProvider) GenerateStream(ctx context.Context, req GenerateRequest, onEvent func(StreamEvent)) (*GenerateResult, error) {
	start := time.Now()

	genCfg := &genai.GenerateContentConfig{
		Tools: req.Tools,
	}
	if strings.TrimSpace(req.SystemInstruction) != "" {
		genCfg.SystemInstruction = genai.NewContentFromText(req.SystemInstruction, genai.RoleUser)
	}
	if req.IncludeThoughts || req.ThinkingBudget != nil || req.ThinkingLevel != "" {
		genCfg.ThinkingConfig = &genai.ThinkingConfig{
			IncludeThoughts: req.IncludeThoughts,
			ThinkingBudget:  req.ThinkingBudget,
			ThinkingLevel:   req.ThinkingLevel,
		}
	}

	acc := NewPartAccumulator()
	var usage *session.Usage

	for resp, err := range p.client.Models.GenerateContentStream(ctx, req.Model, req.Contents, genCfg) {
		if err != nil {
			return nil, err
		}
		if resp == nil {
			continue
		}
		if resp.UsageMetadata != nil {
			usage = session.UsageFromGenAI(resp.UsageMetadata)
		}
		if len(resp.Candidates) == 0 || resp.Candidates[0].Content == nil {
			continue
		}
		for _, part := range resp.Candidates[0].Content.Parts {
			if part == nil {
				continue
			}
			acc.Add(part)
			if onEvent != nil {
				emitPartEvents(part, onEvent)
			}
		}
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	content := acc.Content()
	if len(content.Parts) == 0 {
		return nil, errors.New("gemini returned an empty response with no content parts")
	}

	return &GenerateResult{
		Content:   content,
		Usage:     usage,
		LatencyMs: time.Since(start).Milliseconds(),
	}, nil
}

func emitPartEvents(p *genai.Part, onEvent func(StreamEvent)) {
	if p.Text != "" {
		if p.Thought {
			onEvent(StreamEvent{Kind: EventThoughtDelta, Text: p.Text})
		} else {
			onEvent(StreamEvent{Kind: EventTextDelta, Text: p.Text})
		}
	}
	if p.FunctionCall != nil {
		onEvent(StreamEvent{Kind: EventFunctionCall, FunctionCall: p.FunctionCall})
	}
}

// PartAccumulator reassembles streamed genai.Part chunks into a single valid model Content
// while preserving Thought flags, ThoughtSignature bytes, and FunctionCall metadata losslessly.
type PartAccumulator struct {
	parts []*genai.Part
}

// NewPartAccumulator creates an empty accumulator for a single model turn.
func NewPartAccumulator() *PartAccumulator {
	return &PartAccumulator{}
}

// Add appends or merges a streamed part without dropping Thought or ThoughtSignature fields.
// Gemini's final SSE finish chunk often includes a sentinel empty Part{Text: ""}; because
// Part.Text is omitempty, serializing that empty Part produces `{}` which fails Gemini's
// protobuf `oneof data` validation on the next turn. Empty parts are filtered out here.
func (a *PartAccumulator) Add(p *genai.Part) {
	if p == nil {
		return
	}
	cloned := clonePart(p)

	if !hasOneofData(cloned) {
		// Trailing signature-only chunk: attach to the previous part if unsigned so we never
		// emit a Part lacking a required protobuf oneof data field.
		if len(cloned.ThoughtSignature) > 0 && len(a.parts) > 0 && len(a.parts[len(a.parts)-1].ThoughtSignature) == 0 {
			a.parts[len(a.parts)-1].ThoughtSignature = bytes.Clone(cloned.ThoughtSignature)
		}
		return
	}

	// Only coalesce pure text/thought parts (never merge across FunctionCall or media parts).
	if isPureTextPart(cloned) && len(a.parts) > 0 {
		prev := a.parts[len(a.parts)-1]
		if isPureTextPart(prev) && prev.Thought == cloned.Thought && len(prev.ThoughtSignature) == 0 {
			prev.Text += cloned.Text
			if len(cloned.ThoughtSignature) > 0 {
				prev.ThoughtSignature = bytes.Clone(cloned.ThoughtSignature)
			}
			return
		}
	}

	a.parts = append(a.parts, cloned)
}

func hasOneofData(p *genai.Part) bool {
	return p.Text != "" ||
		p.FunctionCall != nil ||
		p.FunctionResponse != nil ||
		p.InlineData != nil ||
		p.FileData != nil ||
		p.ExecutableCode != nil ||
		p.CodeExecutionResult != nil ||
		p.ToolCall != nil ||
		p.ToolResponse != nil
}

// Content returns the assembled model genai.Content.
func (a *PartAccumulator) Content() *genai.Content {
	parts := make([]*genai.Part, len(a.parts))
	copy(parts, a.parts)
	return &genai.Content{
		Role:  genai.RoleModel,
		Parts: parts,
	}
}

func isPureTextPart(p *genai.Part) bool {
	return p.FunctionCall == nil &&
		p.FunctionResponse == nil &&
		p.InlineData == nil &&
		p.FileData == nil &&
		p.ExecutableCode == nil &&
		p.CodeExecutionResult == nil &&
		p.ToolCall == nil &&
		p.ToolResponse == nil
}

func clonePart(p *genai.Part) *genai.Part {
	cp := *p
	if len(p.ThoughtSignature) > 0 {
		cp.ThoughtSignature = bytes.Clone(p.ThoughtSignature)
	}
	if p.FunctionCall != nil {
		fc := *p.FunctionCall
		if p.FunctionCall.Args != nil {
			fc.Args = maps.Clone(p.FunctionCall.Args)
		}
		cp.FunctionCall = &fc
	}
	if p.FunctionResponse != nil {
		fr := *p.FunctionResponse
		if p.FunctionResponse.Response != nil {
			fr.Response = maps.Clone(p.FunctionResponse.Response)
		}
		cp.FunctionResponse = &fr
	}
	return &cp
}

// ValidateOfficialHost enforces ADR-001: only official Google Gemini API / Vertex AI HTTPS hosts
// are allowed (preventing accidental routing through consumer OAuth shims like CLIProxyAPI).
func ValidateOfficialHost(rawURL string) error {
	trimmed := strings.TrimSpace(rawURL)
	if trimmed == "" {
		return nil
	}
	u, err := url.Parse(trimmed)
	if err != nil {
		return fmt.Errorf("invalid base URL %q: %w", rawURL, err)
	}
	if !strings.EqualFold(u.Scheme, "https") {
		return fmt.Errorf("unofficial base URL %q rejected: HTTPS official Google API endpoint required (ADR-001)", rawURL)
	}
	host := strings.ToLower(u.Hostname())
	if host == "generativelanguage.googleapis.com" || host == "aiplatform.googleapis.com" {
		return nil
	}
	if strings.HasSuffix(host, "-aiplatform.googleapis.com") {
		region := strings.TrimSuffix(host, "-aiplatform.googleapis.com")
		if region != "" && !strings.Contains(region, ".") {
			return nil
		}
	}
	return fmt.Errorf("unofficial base URL host %q rejected: NineEightOne only permits official Google developer endpoints (ADR-001)", host)
}

func validateNoUnofficialBaseURLOverrides() error {
	for _, key := range []string{"GOOGLE_GEMINI_BASE_URL", "GOOGLE_VERTEX_BASE_URL"} {
		if val := strings.TrimSpace(os.Getenv(key)); val != "" {
			if err := ValidateOfficialHost(val); err != nil {
				return fmt.Errorf("%s: %w", key, err)
			}
		}
	}
	return nil
}

func isTruthyEnv(key string) bool {
	v := strings.TrimSpace(strings.ToLower(os.Getenv(key)))
	return v == "1" || v == "true" || v == "yes"
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if s := strings.TrimSpace(v); s != "" {
			return s
		}
	}
	return ""
}
