package tools

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestReadFilePaginationAndCap(t *testing.T) {
	dir := t.TempDir()
	var sb strings.Builder
	for i := 1; i <= 400; i++ {
		fmt.Fprintf(&sb, "line number %d\n", i)
	}
	filePath := filepath.Join(dir, "big.txt")
	if err := os.WriteFile(filePath, []byte(sb.String()), 0o600); err != nil {
		t.Fatal(err)
	}

	reg := NewReadOnlyRegistry(dir)
	res, err := reg.Execute(context.Background(), "read_file", map[string]any{
		"path": "big.txt",
	})
	if err != nil {
		t.Fatalf("Execute failed: %v", err)
	}
	if res["start_line"] != 1 || res["end_line"] != MaxReadLines || res["total_lines"] != 400 {
		t.Fatalf("unexpected bounds: %+v", res)
	}
	if res["truncated"] != true {
		t.Fatalf("expected truncated=true, got %+v", res["truncated"])
	}
	content := res["content"].(string)
	if !strings.HasPrefix(content, "1: line number 1\n") {
		t.Fatalf("expected 1-indexed line prefix, got: %q", content[:40])
	}
	if !strings.Contains(content, "pass start_line=251 to read more") {
		t.Fatalf("expected pagination footer, got tail: %q", content[len(content)-80:])
	}

	// Request second page explicitly.
	res2, err := reg.Execute(context.Background(), "read_file", map[string]any{
		"path":       "big.txt",
		"start_line": 251,
		"end_line":   400,
	})
	if err != nil {
		t.Fatalf("page 2 failed: %v", err)
	}
	if res2["start_line"] != 251 || res2["end_line"] != 400 || res2["truncated"] != false {
		t.Fatalf("unexpected page 2 metadata: %+v", res2)
	}
	content2 := res2["content"].(string)
	if !strings.HasPrefix(content2, "251: line number 251\n") || !strings.Contains(content2, "400: line number 400") {
		t.Fatalf("unexpected page 2 content")
	}
}

func TestReadFileOutsideCWDAndBinaryRejection(t *testing.T) {
	cwd := t.TempDir()
	outside := t.TempDir()

	outsideFile := filepath.Join(outside, "note.txt")
	if err := os.WriteFile(outsideFile, []byte("hello outside\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	binFile := filepath.Join(cwd, "data.bin")
	if err := os.WriteFile(binFile, []byte{0x89, 0x50, 0x4e, 0x47, 0x00, 0x01}, 0o600); err != nil {
		t.Fatal(err)
	}

	reg := NewReadOnlyRegistry(cwd)
	res, err := reg.Execute(context.Background(), "read_file", map[string]any{"path": outsideFile})
	if err != nil {
		t.Fatalf("Execute outside failed: %v", err)
	}
	if !strings.Contains(res["content"].(string), "1: hello outside") {
		t.Fatalf("expected outside file content, got %+v", res)
	}

	binRes, err := reg.Execute(context.Background(), "read_file", map[string]any{"path": "data.bin"})
	if err != nil {
		t.Fatalf("binary rejection should return structured error map, got err: %v", err)
	}
	if _, hasErr := binRes["error"]; !hasErr {
		t.Fatalf("expected error key for binary file, got %+v", binRes)
	}
}

func TestListDirSortingAndSkipsGit(t *testing.T) {
	dir := t.TempDir()
	_ = os.Mkdir(filepath.Join(dir, ".git"), 0o700)
	_ = os.Mkdir(filepath.Join(dir, "cmd"), 0o700)
	_ = os.WriteFile(filepath.Join(dir, "go.mod"), []byte("module test\n"), 0o600)
	_ = os.WriteFile(filepath.Join(dir, "README.md"), []byte("# readme\n"), 0o600)

	reg := NewReadOnlyRegistry(dir)
	res, err := reg.Execute(context.Background(), "list_dir", map[string]any{})
	if err != nil {
		t.Fatalf("list_dir failed: %v", err)
	}
	content := res["content"].(string)
	if strings.Contains(content, ".git") {
		t.Fatalf("expected .git to be skipped, got:\n%s", content)
	}
	lines := strings.Split(content, "\n")
	if len(lines) != 3 || lines[0] != "cmd/" || !strings.HasPrefix(lines[1], "README.md ") || !strings.HasPrefix(lines[2], "go.mod ") {
		t.Fatalf("unexpected sorted listing:\n%s", content)
	}
}
