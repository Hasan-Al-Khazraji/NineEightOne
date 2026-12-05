package session

import (
	"bytes"
	"path/filepath"
	"testing"
	"time"

	"google.golang.org/genai"
)

func TestCreateAppendOpenAndThoughtSignatureRoundTrip(t *testing.T) {
	dir := t.TempDir()
	tree, err := Create(dir, "/tmp/repo", "gemini-2.5-flash")
	if err != nil {
		t.Fatalf("Create failed: %v", err)
	}

	sig := []byte{0xde, 0xad, 0xbe, 0xef, 0x01, 0x02}
	n1, err := tree.Append("", genai.NewContentFromText("hello", genai.RoleUser), nil, 0, false)
	if err != nil {
		t.Fatalf("Append user failed: %v", err)
	}

	modelContent := &genai.Content{
		Role: genai.RoleModel,
		Parts: []*genai.Part{
			{Text: "thinking through files", Thought: true},
			{
				FunctionCall: &genai.FunctionCall{
					ID:   "call_1",
					Name: "read_file",
					Args: map[string]any{"path": "main.go"},
				},
				ThoughtSignature: sig,
			},
		},
	}
	usage := &Usage{PromptTokens: 1000, CachedTokens: 800, ThoughtTokens: 120, OutputTokens: 45, TotalTokens: 1165}
	n2, err := tree.Append(n1.ID, modelContent, usage, 420, false)
	if err != nil {
		t.Fatalf("Append model failed: %v", err)
	}

	// Re-open from disk and verify lossless round-trip.
	reopened, err := Open(tree.Path())
	if err != nil {
		t.Fatalf("Open failed: %v", err)
	}
	if reopened.Header().Model != "gemini-2.5-flash" || reopened.Header().SchemaVersion != SchemaVersion {
		t.Fatalf("unexpected header: %+v", reopened.Header())
	}
	if reopened.ActiveLeaf() != n2.ID {
		t.Fatalf("expected active leaf %s, got %s", n2.ID, reopened.ActiveLeaf())
	}

	ancestors, err := reopened.Ancestors(reopened.ActiveLeaf())
	if err != nil {
		t.Fatalf("Ancestors failed: %v", err)
	}
	if len(ancestors) != 2 {
		t.Fatalf("expected 2 ancestors, got %d", len(ancestors))
	}
	gotModel := ancestors[1]
	if !gotModel.Content.Parts[0].Thought || gotModel.Content.Parts[0].Text != "thinking through files" {
		t.Fatalf("thought part lost on round-trip: %+v", gotModel.Content.Parts[0])
	}
	gotCall := gotModel.Content.Parts[1]
	if gotCall.FunctionCall == nil || gotCall.FunctionCall.ID != "call_1" || gotCall.FunctionCall.Name != "read_file" {
		t.Fatalf("functionCall lost on round-trip: %+v", gotCall)
	}
	if !bytes.Equal(gotCall.ThoughtSignature, sig) {
		t.Fatalf("ThoughtSignature mismatch: got %x, want %x", gotCall.ThoughtSignature, sig)
	}
	if gotModel.Usage == nil || gotModel.Usage.CachedTokens != 800 || gotModel.Usage.CacheHitPct() != 80.0 {
		t.Fatalf("unexpected usage: %+v", gotModel.Usage)
	}
}

func TestTreeBranchingAndDeadAuditBranch(t *testing.T) {
	dir := t.TempDir()
	tree, err := Create(dir, "/tmp/repo", "gemini-2.5-flash")
	if err != nil {
		t.Fatalf("Create failed: %v", err)
	}

	u1, _ := tree.Append("", genai.NewContentFromText("turn 1", genai.RoleUser), nil, 0, false)
	m1, _ := tree.Append(u1.ID, genai.NewContentFromText("reply 1", genai.RoleModel), nil, 100, false)

	// Simulate aborted step-0 prompt: appended to JSONL for audit, then activeLeaf rolled back to m1.
	abortedU2, _ := tree.Append(m1.ID, genai.NewContentFromText("aborted turn 2", genai.RoleUser), nil, 0, false)
	if err := tree.SetActiveLeaf(m1.ID); err != nil {
		t.Fatalf("SetActiveLeaf failed: %v", err)
	}

	// Next prompt forks cleanly from m1, ignoring abortedU2.
	u2Good, _ := tree.Append(tree.ActiveLeaf(), genai.NewContentFromText("good turn 2", genai.RoleUser), nil, 0, false)

	if tree.NodeCount() != 4 {
		t.Fatalf("expected 4 total nodes on disk (including dead branch), got %d", tree.NodeCount())
	}
	path, err := tree.Ancestors(u2Good.ID)
	if err != nil {
		t.Fatalf("Ancestors failed: %v", err)
	}
	if len(path) != 3 {
		t.Fatalf("expected 3 nodes on active branch, got %d", len(path))
	}
	for _, n := range path {
		if n.ID == abortedU2.ID {
			t.Fatalf("aborted node should not appear on active branch")
		}
	}
}

func TestBuildWireContentsCoalescesConsecutiveUserTurns(t *testing.T) {
	dir := t.TempDir()
	tree, err := Create(dir, "/tmp/repo", "gemini-2.5-flash")
	if err != nil {
		t.Fatalf("Create failed: %v", err)
	}

	u1, _ := tree.Append("", genai.NewContentFromText("inspect repo", genai.RoleUser), nil, 0, false)
	m1, _ := tree.Append(u1.ID, &genai.Content{
		Role: genai.RoleModel,
		Parts: []*genai.Part{
			{FunctionCall: &genai.FunctionCall{ID: "c1", Name: "list_dir", Args: map[string]any{"path": "."}}},
		},
	}, nil, 50, false)
	fnResp, _ := tree.Append(m1.ID, &genai.Content{
		Role: genai.RoleUser,
		Parts: []*genai.Part{
			{FunctionResponse: &genai.FunctionResponse{ID: "c1", Name: "list_dir", Response: map[string]any{"output": "main.go"}}},
		},
	}, nil, 0, true)

	// User sends a new steering message right after a mid-tool or step-1 stream abort.
	u2, _ := tree.Append(fnResp.ID, genai.NewContentFromText("stop there and summarize", genai.RoleUser), nil, 0, false)

	wire, err := tree.BuildWireContents(u2.ID)
	if err != nil {
		t.Fatalf("BuildWireContents failed: %v", err)
	}
	if len(wire) != 3 {
		t.Fatalf("expected 3 wire turns (user -> model -> coalesced user), got %d", len(wire))
	}
	if wire[0].Role != genai.RoleUser || wire[1].Role != genai.RoleModel || wire[2].Role != genai.RoleUser {
		t.Fatalf("unexpected roles: %s, %s, %s", wire[0].Role, wire[1].Role, wire[2].Role)
	}
	if len(wire[2].Parts) != 2 {
		t.Fatalf("expected coalesced user turn to have 2 parts (FunctionResponse + Text), got %d", len(wire[2].Parts))
	}
	if wire[2].Parts[0].FunctionResponse == nil || wire[2].Parts[1].Text != "stop there and summarize" {
		t.Fatalf("unexpected coalesced parts: %+v", wire[2].Parts)
	}
}

func TestFindSessionPrefersCurrentCWDAndPrefix(t *testing.T) {
	dir := t.TempDir()
	s1, err := Create(dir, "/work/a", "gemini-2.5-flash")
	if err != nil {
		t.Fatal(err)
	}
	time.Sleep(15 * time.Millisecond)
	s2, err := Create(dir, "/work/b", "gemini-2.5-flash")
	if err != nil {
		t.Fatal(err)
	}

	gotA, err := FindSession(dir, "/work/a", "")
	if err != nil {
		t.Fatalf("FindSession /work/a failed: %v", err)
	}
	if filepath.Base(gotA) != filepath.Base(s1.Path()) {
		t.Fatalf("expected session for /work/a (%s), got %s", s1.Path(), gotA)
	}

	gotPrefix, err := FindSession(dir, "/work/a", s2.Header().SessionID)
	if err != nil {
		t.Fatalf("FindSession prefix failed: %v", err)
	}
	if filepath.Base(gotPrefix) != filepath.Base(s2.Path()) {
		t.Fatalf("expected prefix match %s, got %s", s2.Path(), gotPrefix)
	}
}
