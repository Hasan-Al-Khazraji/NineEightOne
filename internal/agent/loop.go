package agent

import (
	"context"
	"errors"
	"fmt"

	"github.com/Hasan-Al-Khazraji/NineEightOne/internal/provider"
	"github.com/Hasan-Al-Khazraji/NineEightOne/internal/session"
	"github.com/Hasan-Al-Khazraji/NineEightOne/internal/tools"
	"google.golang.org/genai"
)

const (
	// DefaultMaxSteps bounds consecutive model/tool iterations per user prompt (ADR-005).
	DefaultMaxSteps = 25
)

// ErrMaxStepsReached is returned when the model exceeds MaxSteps tool iterations in one turn.
var ErrMaxStepsReached = errors.New("maximum tool steps reached")

// Callbacks decouples loop execution from terminal/TUI/benchmark presentation.
type Callbacks struct {
	OnThoughtDelta  func(text string)
	OnTextDelta     func(text string)
	OnToolStart     func(call *genai.FunctionCall)
	OnToolEnd       func(call *genai.FunctionCall, response map[string]any, aborted bool)
	OnTurnTelemetry func(step int, usage *session.Usage, latencyMs int64)
	OnAborted       func(reason string)
}

// Config configures a Loop 0 Agent instance.
type Config struct {
	Provider          provider.Provider
	Session           *session.Tree
	Tools             *tools.Registry
	Model             string
	SystemInstruction string
	IncludeThoughts   bool
	ThinkingBudget    *int32
	ThinkingLevel     genai.ThinkingLevel
	MaxSteps          int
	Callbacks         Callbacks
}

// Agent drives the stateless AssembleContext -> Stream -> ExecuteTools -> AppendNode loop.
type Agent struct {
	provider          provider.Provider
	session           *session.Tree
	tools             *tools.Registry
	model             string
	systemInstruction string
	includeThoughts   bool
	thinkingBudget    *int32
	thinkingLevel     genai.ThinkingLevel
	maxSteps          int
	cb                Callbacks
}

// New constructs an Agent with validated defaults.
func New(cfg Config) (*Agent, error) {
	if cfg.Provider == nil {
		return nil, errors.New("agent requires a non-nil Provider")
	}
	if cfg.Session == nil {
		return nil, errors.New("agent requires a non-nil Session")
	}
	if cfg.Tools == nil {
		return nil, errors.New("agent requires a non-nil Tools registry")
	}
	maxSteps := cfg.MaxSteps
	if maxSteps <= 0 {
		maxSteps = DefaultMaxSteps
	}
	return &Agent{
		provider:          cfg.Provider,
		session:           cfg.Session,
		tools:             cfg.Tools,
		model:             cfg.Model,
		systemInstruction: cfg.SystemInstruction,
		includeThoughts:   cfg.IncludeThoughts,
		thinkingBudget:    cfg.ThinkingBudget,
		thinkingLevel:     cfg.ThinkingLevel,
		maxSteps:          maxSteps,
		cb:                cfg.Callbacks,
	}, nil
}

// DefaultSystemPrompt returns a static, KV-cache-friendly system instruction for Loop 0.
func DefaultSystemPrompt(cwd string) string {
	return fmt.Sprintf(
		"You are neo (NineEightOne), a concise, systems-minded coding assistant operating in %s.\n"+
			"Use read_file and list_dir to inspect files directly before making claims about the codebase.\n"+
			"When reading large files, use start_line and end_line to paginate cleanly.",
		cwd,
	)
}

// RunTurn executes a single user prompt through as many model/tool steps as needed (up to MaxSteps).
//
// Abort semantics (ADR-004 & ADR-005):
//   - Step 0 mid-stream Ctrl+C: rolls back ActiveLeaf to prePromptLeaf (aborted prompt stays in
//     .jsonl as an unreferenced audit branch; active branch remains at the last completed turn).
//   - Step k>=1 mid-stream Ctrl+C: rolls back ONLY that single uncommitted model stream, keeping
//     all prior completed tool steps intact.
//   - Mid-tool-execution Ctrl+C: emits a single RoleUser functionResponse node covering ALL N
//     functionCalls from the model turn (real output for completed calls + synthetic
//     {"error": "aborted by user"} for cancelled/unstarted calls) so no dangling call ever rests
//     at a tree leaf.
func (a *Agent) RunTurn(ctx context.Context, userPrompt string) error {
	prePromptLeaf := a.session.ActiveLeaf()

	if _, err := a.session.Append(
		prePromptLeaf,
		genai.NewContentFromText(userPrompt, genai.RoleUser),
		nil,
		0,
		false,
	); err != nil {
		return fmt.Errorf("persist user prompt: %w", err)
	}

	toolDecls := a.tools.Declarations()

	for step := 0; step < a.maxSteps; step++ {
		wireContents, err := a.session.BuildWireContents(a.session.ActiveLeaf())
		if err != nil {
			return fmt.Errorf("assemble wire contents: %w", err)
		}

		req := provider.GenerateRequest{
			Model:             a.model,
			SystemInstruction: a.systemInstruction,
			Contents:          wireContents,
			Tools:             toolDecls,
			IncludeThoughts:   a.includeThoughts,
			ThinkingBudget:    a.thinkingBudget,
			ThinkingLevel:     a.thinkingLevel,
		}

		res, err := a.provider.GenerateStream(ctx, req, func(ev provider.StreamEvent) {
			switch ev.Kind {
			case provider.EventThoughtDelta:
				if a.cb.OnThoughtDelta != nil {
					a.cb.OnThoughtDelta(ev.Text)
				}
			case provider.EventTextDelta:
				if a.cb.OnTextDelta != nil {
					a.cb.OnTextDelta(ev.Text)
				}
			}
		})
		if err != nil {
			if step == 0 {
				// Roll back uncommitted user prompt on active branch so next turn starts cleanly.
				_ = a.session.SetActiveLeaf(prePromptLeaf)
			}
			if errors.Is(err, context.Canceled) || ctx.Err() != nil {
				if a.cb.OnAborted != nil {
					if step == 0 {
						a.cb.OnAborted("model stream aborted; rolled back uncommitted turn")
					} else {
						a.cb.OnAborted("model stream aborted; prior completed tool steps preserved")
					}
				}
				return context.Canceled
			}
			return err
		}

		if _, err := a.session.Append(
			a.session.ActiveLeaf(),
			res.Content,
			res.Usage,
			res.LatencyMs,
			false,
		); err != nil {
			return fmt.Errorf("persist model turn: %w", err)
		}

		if a.cb.OnTurnTelemetry != nil {
			a.cb.OnTurnTelemetry(step+1, res.Usage, res.LatencyMs)
		}

		calls := extractFunctionCalls(res.Content)
		if len(calls) == 0 {
			return nil
		}

		respParts := make([]*genai.Part, 0, len(calls))
		aborted := false

		for _, fc := range calls {
			if ctx.Err() != nil {
				aborted = true
				synthetic := map[string]any{"error": "aborted by user"}
				if a.cb.OnToolEnd != nil {
					a.cb.OnToolEnd(fc, synthetic, true)
				}
				respParts = append(respParts, functionResponsePart(fc, synthetic))
				continue
			}

			if a.cb.OnToolStart != nil {
				a.cb.OnToolStart(fc)
			}

			out, execErr := a.tools.Execute(ctx, fc.Name, fc.Args)
			callAborted := false
			if ctx.Err() != nil || errors.Is(execErr, context.Canceled) {
				aborted = true
				callAborted = true
				out = map[string]any{"error": "aborted by user"}
			} else if execErr != nil {
				out = map[string]any{"error": execErr.Error()}
			}

			if a.cb.OnToolEnd != nil {
				a.cb.OnToolEnd(fc, out, callAborted)
			}
			respParts = append(respParts, functionResponsePart(fc, out))
		}

		respContent := &genai.Content{
			Role:  genai.RoleUser,
			Parts: respParts,
		}
		if _, err := a.session.Append(
			a.session.ActiveLeaf(),
			respContent,
			nil,
			0,
			aborted,
		); err != nil {
			return fmt.Errorf("persist tool response: %w", err)
		}

		if aborted {
			if a.cb.OnAborted != nil {
				a.cb.OnAborted("tool execution aborted; synthetic error responses persisted")
			}
			return context.Canceled
		}
	}

	return fmt.Errorf("%w (%d)", ErrMaxStepsReached, a.maxSteps)
}

func extractFunctionCalls(content *genai.Content) []*genai.FunctionCall {
	if content == nil {
		return nil
	}
	var calls []*genai.FunctionCall
	for _, p := range content.Parts {
		if p != nil && p.FunctionCall != nil {
			calls = append(calls, p.FunctionCall)
		}
	}
	return calls
}

func functionResponsePart(fc *genai.FunctionCall, response map[string]any) *genai.Part {
	return &genai.Part{
		FunctionResponse: &genai.FunctionResponse{
			ID:       fc.ID,
			Name:     fc.Name,
			Response: response,
		},
	}
}
