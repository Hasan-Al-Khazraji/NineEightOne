package provider

import (
	"bytes"
	"testing"

	"google.golang.org/genai"
)

func TestPartAccumulatorPreservesThoughtsSignaturesAndParallelCalls(t *testing.T) {
	sig1 := []byte("sig-thought-1")
	sig2 := []byte("sig-func-call-1")

	acc := NewPartAccumulator()
	// Streamed thought deltas followed by a trailing signature on the last thought chunk.
	acc.Add(&genai.Part{Text: "Step 1: ", Thought: true})
	acc.Add(&genai.Part{Text: "check files.", Thought: true, ThoughtSignature: sig1})
	// Streamed answer text deltas.
	acc.Add(&genai.Part{Text: "Let me inspect "})
	acc.Add(&genai.Part{Text: "the repo."})
	// Parallel function calls where ThoughtSignature attaches to the first call.
	acc.Add(&genai.Part{
		FunctionCall: &genai.FunctionCall{
			ID:   "call_a",
			Name: "list_dir",
			Args: map[string]any{"path": "."},
		},
		ThoughtSignature: sig2,
	})
	acc.Add(&genai.Part{
		FunctionCall: &genai.FunctionCall{
			ID:   "call_b",
			Name: "read_file",
			Args: map[string]any{"path": "go.mod"},
		},
	})

	content := acc.Content()
	if content.Role != genai.RoleModel {
		t.Fatalf("expected role model, got %q", content.Role)
	}
	if len(content.Parts) != 4 {
		t.Fatalf("expected 4 parts (thought, text, call_a, call_b), got %d", len(content.Parts))
	}

	if !content.Parts[0].Thought || content.Parts[0].Text != "Step 1: check files." || !bytes.Equal(content.Parts[0].ThoughtSignature, sig1) {
		t.Fatalf("thought part mismatch: %+v", content.Parts[0])
	}
	if content.Parts[1].Thought || content.Parts[1].Text != "Let me inspect the repo." {
		t.Fatalf("text part mismatch: %+v", content.Parts[1])
	}
	if content.Parts[2].FunctionCall == nil || content.Parts[2].FunctionCall.ID != "call_a" || !bytes.Equal(content.Parts[2].ThoughtSignature, sig2) {
		t.Fatalf("first functionCall or its ThoughtSignature lost: %+v", content.Parts[2])
	}
	if content.Parts[3].FunctionCall == nil || content.Parts[3].FunctionCall.ID != "call_b" {
		t.Fatalf("second functionCall lost: %+v", content.Parts[3])
	}
}

func TestPartAccumulatorDoesNotMergeAfterSignature(t *testing.T) {
	sig := []byte("sealed-sig")
	acc := NewPartAccumulator()
	acc.Add(&genai.Part{Text: "first", Thought: false, ThoughtSignature: sig})
	acc.Add(&genai.Part{Text: "second", Thought: false})

	content := acc.Content()
	if len(content.Parts) != 2 {
		t.Fatalf("expected 2 separate parts to keep signature binding intact, got %d", len(content.Parts))
	}
	if !bytes.Equal(content.Parts[0].ThoughtSignature, sig) || content.Parts[1].Text != "second" {
		t.Fatalf("unexpected parts: %+v", content.Parts)
	}
}

func TestPartAccumulatorDropsEmptySSEFinishChunkPart(t *testing.T) {
	sig := []byte("call-sig")
	acc := NewPartAccumulator()
	acc.Add(&genai.Part{
		FunctionCall: &genai.FunctionCall{
			ID:   "call_1",
			Name: "list_dir",
			Args: map[string]any{"path": "cmd/neo"},
		},
		ThoughtSignature: sig,
	})
	// Gemini's final SSE chunk frequently emits an empty sentinel Part{Text: ""}.
	acc.Add(&genai.Part{Text: ""})

	content := acc.Content()
	if len(content.Parts) != 1 {
		t.Fatalf("expected empty sentinel part to be dropped (len=1), got len=%d: %+v", len(content.Parts), content.Parts)
	}
	if content.Parts[0].FunctionCall == nil || !bytes.Equal(content.Parts[0].ThoughtSignature, sig) {
		t.Fatalf("expected FunctionCall + ThoughtSignature intact, got %+v", content.Parts[0])
	}
}

func TestPartAccumulatorAttachesTrailingSignatureOnlyChunk(t *testing.T) {
	sig := []byte("trailing-sig")
	acc := NewPartAccumulator()
	acc.Add(&genai.Part{Text: "thinking...", Thought: true})
	acc.Add(&genai.Part{ThoughtSignature: sig})

	content := acc.Content()
	if len(content.Parts) != 1 {
		t.Fatalf("expected 1 part with attached signature, got %d", len(content.Parts))
	}
	if !bytes.Equal(content.Parts[0].ThoughtSignature, sig) {
		t.Fatalf("expected trailing signature attached, got %x", content.Parts[0].ThoughtSignature)
	}
}

func TestValidateOfficialHost(t *testing.T) {
	allowed := []string{
		"",
		"https://generativelanguage.googleapis.com",
		"https://generativelanguage.googleapis.com/",
		"https://us-central1-aiplatform.googleapis.com",
		"https://aiplatform.googleapis.com",
	}
	for _, u := range allowed {
		if err := ValidateOfficialHost(u); err != nil {
			t.Errorf("expected %q to be allowed, got error: %v", u, err)
		}
	}

	blocked := []string{
		"http://generativelanguage.googleapis.com",
		"http://localhost:8317",
		"https://127.0.0.1:8080",
		"https://proxy.example.com",
		"https://evil-generativelanguage.googleapis.com.attacker.com",
	}
	for _, u := range blocked {
		if err := ValidateOfficialHost(u); err == nil {
			t.Errorf("expected %q to be rejected by ADR-001 host guardrail", u)
		}
	}
}
