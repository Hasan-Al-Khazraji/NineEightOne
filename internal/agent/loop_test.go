package agent

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/Hasan-Al-Khazraji/NineEightOne/internal/provider"
	"github.com/Hasan-Al-Khazraji/NineEightOne/internal/session"
	"github.com/Hasan-Al-Khazraji/NineEightOne/internal/tools"
	"google.golang.org/genai"
)

type mockStep func(ctx context.Context, req provider.GenerateRequest, onEvent func(provider.StreamEvent)) (*provider.GenerateResult, error)

type mockProvider struct {
	steps    []mockStep
	requests []provider.GenerateRequest
	callIdx  int
}

func (m *mockProvider) GenerateStream(ctx context.Context, req provider.GenerateRequest, onEvent func(provider.StreamEvent)) (*provider.GenerateResult, error) {
	m.requests = append(m.requests, req)
	if m.callIdx >= len(m.steps) {
		return nil, errors.New("unexpected extra provider call")
	}
	fn := m.steps[m.callIdx]
	m.callIdx++
	return fn(ctx, req, onEvent)
}

type blockingTool struct {
	name   string
	cancel context.CancelFunc
}

func (b *blockingTool) Name() string { return b.name }
func (b *blockingTool) Declaration() *genai.FunctionDeclaration {
	return &genai.FunctionDeclaration{Name: b.name, Description: "cancels ctx"}
}
func (b *blockingTool) Execute(ctx context.Context, _ map[string]any) (map[string]any, error) {
	b.cancel()
	return nil, ctx.Err()
}

func TestAgentMultiStepToolLoopAndThoughtSignaturePreservation(t *testing.T) {
	workDir := t.TempDir()
	sessionDir := t.TempDir()
	_ = os.WriteFile(filepath.Join(workDir, "hello.txt"), []byte("gravity is 9.81\n"), 0o600)

	tree, err := session.Create(sessionDir, workDir, "gemini-2.5-flash")
	if err != nil {
		t.Fatal(err)
	}

	sig := []byte("opaque-thought-signature-v1")
	mp := &mockProvider{
		steps: []mockStep{
			func(ctx context.Context, req provider.GenerateRequest, onEvent func(provider.StreamEvent)) (*provider.GenerateResult, error) {
				onEvent(provider.StreamEvent{Kind: provider.EventThoughtDelta, Text: "need to read hello.txt"})
				return &provider.GenerateResult{
					Content: &genai.Content{
						Role: genai.RoleModel,
						Parts: []*genai.Part{
							{Text: "need to read hello.txt", Thought: true},
							{
								FunctionCall: &genai.FunctionCall{
									ID:   "fc_1",
									Name: "read_file",
									Args: map[string]any{"path": "hello.txt"},
								},
								ThoughtSignature: sig,
							},
						},
					},
					Usage:     &session.Usage{PromptTokens: 100, CachedTokens: 0, ThoughtTokens: 20, OutputTokens: 15},
					LatencyMs: 120,
				}, nil
			},
			func(ctx context.Context, req provider.GenerateRequest, onEvent func(provider.StreamEvent)) (*provider.GenerateResult, error) {
				onEvent(provider.StreamEvent{Kind: provider.EventTextDelta, Text: "It says gravity is 9.81."})
				return &provider.GenerateResult{
					Content:   genai.NewContentFromText("It says gravity is 9.81.", genai.RoleModel),
					Usage:     &session.Usage{PromptTokens: 200, CachedTokens: 150, ThoughtTokens: 10, OutputTokens: 12},
					LatencyMs: 90,
				}, nil
			},
		},
	}

	ag, err := New(Config{
		Provider:        mp,
		Session:         tree,
		Tools:           tools.NewReadOnlyRegistry(workDir),
		Model:           "gemini-2.5-flash",
		IncludeThoughts: true,
	})
	if err != nil {
		t.Fatal(err)
	}

	if err := ag.RunTurn(context.Background(), "what is in hello.txt?"); err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}

	// Verify second request sent Thought + ThoughtSignature + FunctionResponse faithfully.
	if len(mp.requests) != 2 {
		t.Fatalf("expected 2 model calls, got %d", len(mp.requests))
	}
	req2Contents := mp.requests[1].Contents
	if len(req2Contents) != 3 {
		t.Fatalf("expected 3 contents in step 2 (user, model, user/fnResp), got %d", len(req2Contents))
	}
	modelParts := req2Contents[1].Parts
	if !modelParts[0].Thought || !bytes.Equal(modelParts[1].ThoughtSignature, sig) {
		t.Fatalf("Thought or ThoughtSignature dropped between turns: %+v", modelParts)
	}
	fnResp := req2Contents[2].Parts[0].FunctionResponse
	if fnResp == nil || fnResp.ID != "fc_1" || fnResp.Name != "read_file" {
		t.Fatalf("unexpected functionResponse: %+v", fnResp)
	}
}

func TestAgentStep0MidStreamAbortRollsBackOnlyUncommittedPrompt(t *testing.T) {
	workDir := t.TempDir()
	tree, _ := session.Create(t.TempDir(), workDir, "gemini-2.5-flash")

	// Seed a completed prior turn.
	u1, _ := tree.Append("", genai.NewContentFromText("hi", genai.RoleUser), nil, 0, false)
	m1, _ := tree.Append(u1.ID, genai.NewContentFromText("hello", genai.RoleModel), nil, 50, false)

	ctx, cancel := context.WithCancel(context.Background())
	mp := &mockProvider{
		steps: []mockStep{
			func(ctx context.Context, req provider.GenerateRequest, onEvent func(provider.StreamEvent)) (*provider.GenerateResult, error) {
				cancel()
				return nil, context.Canceled
			},
		},
	}

	ag, _ := New(Config{
		Provider: mp,
		Session:  tree,
		Tools:    tools.NewReadOnlyRegistry(workDir),
		Model:    "gemini-2.5-flash",
	})

	err := ag.RunTurn(ctx, "abort me")
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
	if tree.ActiveLeaf() != m1.ID {
		t.Fatalf("expected active leaf rolled back to %s, got %s", m1.ID, tree.ActiveLeaf())
	}
	if tree.NodeCount() != 3 {
		t.Fatalf("expected aborted prompt to remain in JSONL audit log (3 nodes), got %d", tree.NodeCount())
	}
}

func TestAgentStep1MidStreamAbortPreservesCompletedToolStep(t *testing.T) {
	workDir := t.TempDir()
	_ = os.WriteFile(filepath.Join(workDir, "a.txt"), []byte("alpha\n"), 0o600)
	tree, _ := session.Create(t.TempDir(), workDir, "gemini-2.5-flash")

	ctx, cancel := context.WithCancel(context.Background())
	mp := &mockProvider{
		steps: []mockStep{
			// Step 0 succeeds and calls read_file.
			func(ctx context.Context, req provider.GenerateRequest, onEvent func(provider.StreamEvent)) (*provider.GenerateResult, error) {
				return &provider.GenerateResult{
					Content: &genai.Content{
						Role: genai.RoleModel,
						Parts: []*genai.Part{
							{FunctionCall: &genai.FunctionCall{ID: "c1", Name: "read_file", Args: map[string]any{"path": "a.txt"}}},
						},
					},
				}, nil
			},
			// Step 1 is aborted mid-stream by Ctrl+C.
			func(ctx context.Context, req provider.GenerateRequest, onEvent func(provider.StreamEvent)) (*provider.GenerateResult, error) {
				cancel()
				return nil, context.Canceled
			},
			// Next user turn should see the preserved tool step + coalesced follow-up prompt!
			func(ctx context.Context, req provider.GenerateRequest, onEvent func(provider.StreamEvent)) (*provider.GenerateResult, error) {
				return &provider.GenerateResult{
					Content: genai.NewContentFromText("Got it, summarized.", genai.RoleModel),
				}, nil
			},
		},
	}

	ag, _ := New(Config{
		Provider: mp,
		Session:  tree,
		Tools:    tools.NewReadOnlyRegistry(workDir),
		Model:    "gemini-2.5-flash",
	})

	if err := ag.RunTurn(ctx, "read a.txt"); !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled on step 1 abort, got %v", err)
	}

	// Prior step (user -> model/call -> user/resp) must remain committed!
	ancestors, err := tree.Ancestors(tree.ActiveLeaf())
	if err != nil || len(ancestors) != 3 {
		t.Fatalf("expected 3 preserved nodes after step-1 abort, got %d (err=%v)", len(ancestors), err)
	}

	// Follow-up user prompt succeeds with valid alternating wire contents.
	if err := ag.RunTurn(context.Background(), "just summarize a.txt"); err != nil {
		t.Fatalf("follow-up RunTurn failed: %v", err)
	}
	wire := mp.requests[2].Contents
	if len(wire) != 3 || wire[0].Role != genai.RoleUser || wire[1].Role != genai.RoleModel || wire[2].Role != genai.RoleUser {
		t.Fatalf("expected coalesced alternating wire history [user, model, user], got len=%d", len(wire))
	}
	if len(wire[2].Parts) != 2 || wire[2].Parts[0].FunctionResponse == nil || wire[2].Parts[1].Text != "just summarize a.txt" {
		t.Fatalf("expected coalesced FunctionResponse + follow-up text, got %+v", wire[2].Parts)
	}
}

func TestAgentMidToolAbortEmitsSyntheticResponsesForAllParallelCalls(t *testing.T) {
	workDir := t.TempDir()
	_ = os.WriteFile(filepath.Join(workDir, "ok.txt"), []byte("ok\n"), 0o600)
	tree, _ := session.Create(t.TempDir(), workDir, "gemini-2.5-flash")

	ctx, cancel := context.WithCancel(context.Background())
	reg := tools.NewReadOnlyRegistry(workDir)
	reg.Register(&blockingTool{name: "slow_tool", cancel: cancel})

	mp := &mockProvider{
		steps: []mockStep{
			func(ctx context.Context, req provider.GenerateRequest, onEvent func(provider.StreamEvent)) (*provider.GenerateResult, error) {
				return &provider.GenerateResult{
					Content: &genai.Content{
						Role: genai.RoleModel,
						Parts: []*genai.Part{
							{FunctionCall: &genai.FunctionCall{ID: "p1", Name: "read_file", Args: map[string]any{"path": "ok.txt"}}},
							{FunctionCall: &genai.FunctionCall{ID: "p2", Name: "slow_tool", Args: map[string]any{}}},
							{FunctionCall: &genai.FunctionCall{ID: "p3", Name: "read_file", Args: map[string]any{"path": "ok.txt"}}},
						},
					},
				}, nil
			},
		},
	}

	ag, _ := New(Config{
		Provider: mp,
		Session:  tree,
		Tools:    reg,
		Model:    "gemini-2.5-flash",
	})

	err := ag.RunTurn(ctx, "run 3 parallel tools")
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}

	ancestors, err := tree.Ancestors(tree.ActiveLeaf())
	if err != nil || len(ancestors) != 3 {
		t.Fatalf("expected 3 nodes (user, model[3 calls], user[3 responses]), got %d (err=%v)", len(ancestors), err)
	}
	respNode := ancestors[2]
	if !respNode.Aborted {
		t.Fatalf("expected Aborted=true on tool response node")
	}
	if len(respNode.Content.Parts) != 3 {
		t.Fatalf("expected exactly 3 functionResponse parts matching all 3 calls, got %d", len(respNode.Content.Parts))
	}
	// Call 1 succeeded; calls 2 and 3 got synthetic aborted error responses with matching IDs.
	r1 := respNode.Content.Parts[0].FunctionResponse
	r2 := respNode.Content.Parts[1].FunctionResponse
	r3 := respNode.Content.Parts[2].FunctionResponse
	if r1.ID != "p1" || r1.Response["error"] != nil {
		t.Fatalf("expected p1 real result, got %+v", r1)
	}
	if r2.ID != "p2" || r2.Response["error"] != "aborted by user" {
		t.Fatalf("expected p2 synthetic abort error, got %+v", r2)
	}
	if r3.ID != "p3" || r3.Response["error"] != "aborted by user" {
		t.Fatalf("expected p3 synthetic abort error, got %+v", r3)
	}
}

func TestAgentMaxStepsSafetyCap(t *testing.T) {
	workDir := t.TempDir()
	tree, _ := session.Create(t.TempDir(), workDir, "gemini-2.5-flash")

	loopCall := func(ctx context.Context, req provider.GenerateRequest, onEvent func(provider.StreamEvent)) (*provider.GenerateResult, error) {
		return &provider.GenerateResult{
			Content: &genai.Content{
				Role: genai.RoleModel,
				Parts: []*genai.Part{
					{FunctionCall: &genai.FunctionCall{ID: "loop", Name: "list_dir", Args: map[string]any{"path": "."}}},
				},
			},
		}, nil
	}

	mp := &mockProvider{steps: []mockStep{loopCall, loopCall}}
	ag, _ := New(Config{
		Provider: mp,
		Session:  tree,
		Tools:    tools.NewReadOnlyRegistry(workDir),
		Model:    "gemini-2.5-flash",
		MaxSteps: 2,
	})

	err := ag.RunTurn(context.Background(), "infinite loop")
	if !errors.Is(err, ErrMaxStepsReached) {
		t.Fatalf("expected ErrMaxStepsReached, got %v", err)
	}
	// Resting leaf must still be a FunctionResponse (never a dangling FunctionCall).
	ancestors, _ := tree.Ancestors(tree.ActiveLeaf())
	last := ancestors[len(ancestors)-1]
	if last.Content.Role != genai.RoleUser || last.Content.Parts[0].FunctionResponse == nil {
		t.Fatalf("expected resting leaf to be a valid functionResponse, got %+v", last.Content)
	}
}
