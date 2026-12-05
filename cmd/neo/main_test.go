package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/Hasan-Al-Khazraji/NineEightOne/internal/session"
	"google.golang.org/genai"
)

func TestParseThinking(t *testing.T) {
	inc, budget, level, err := parseThinking("on")
	if err != nil || !inc || budget != nil || level != "" {
		t.Fatalf("on: got (%v, %v, %q, %v)", inc, budget, level, err)
	}

	inc, budget, level, err = parseThinking("off")
	if err != nil || inc || budget == nil || *budget != 0 || level != "" {
		t.Fatalf("off: got (%v, %v, %q, %v)", inc, budget, level, err)
	}

	inc, budget, level, err = parseThinking("high")
	if err != nil || !inc || budget != nil || level != genai.ThinkingLevelHigh {
		t.Fatalf("high: got (%v, %v, %q, %v)", inc, budget, level, err)
	}

	inc, budget, level, err = parseThinking("minimal")
	if err != nil || !inc || budget != nil || level != genai.ThinkingLevelMinimal {
		t.Fatalf("minimal: got (%v, %v, %q, %v)", inc, budget, level, err)
	}

	inc, budget, level, err = parseThinking("2048")
	if err != nil || !inc || budget == nil || *budget != 2048 || level != "" {
		t.Fatalf("2048: got (%v, %v, %q, %v)", inc, budget, level, err)
	}

	if _, _, _, err := parseThinking("invalid"); err == nil {
		t.Fatalf("expected error for invalid thinking value")
	}
}

func TestOptionalStringFlag(t *testing.T) {
	var f optionalStringFlag
	if err := f.Set("true"); err != nil || !f.set || f.value != "" {
		t.Fatalf("bare --resume failed: %+v, err=%v", f, err)
	}
	if err := f.Set("20261205"); err != nil || !f.set || f.value != "20261205" {
		t.Fatalf("--resume=prefix failed: %+v, err=%v", f, err)
	}
	if err := f.Set("false"); err != nil || f.set || f.value != "" {
		t.Fatalf("--resume=false failed: %+v, err=%v", f, err)
	}
}

func TestFormatIntAndRenderer(t *testing.T) {
	if got := formatInt(0); got != "0" {
		t.Fatalf("got %q, want 0", got)
	}
	if got := formatInt(4210); got != "4,210" {
		t.Fatalf("got %q, want 4,210", got)
	}
	if got := formatInt(1234567); got != "1,234,567" {
		t.Fatalf("got %q, want 1,234,567", got)
	}

	var buf bytes.Buffer
	r := newTerminalRenderer(&buf, false)
	r.onThoughtDelta("checking main.go")
	r.onTextDelta("Here is the explanation.")
	r.onTelemetry(2, &session.Usage{PromptTokens: 4210, CachedTokens: 3840, ThoughtTokens: 612, OutputTokens: 184}, 1420)
	r.finishTurn()

	out := buf.String()
	for _, want := range []string{"thought:", "checking main.go", "Here is the explanation.", "[step 2 | in: 4,210 (cached: 3,840 / 91%) | thought: 612 | out: 184 | 1.42s]"} {
		if !strings.Contains(out, want) {
			t.Errorf("renderer output missing %q:\n%s", want, out)
		}
	}
}

func TestLoadDotEnvNonOverriding(t *testing.T) {
	envFile := filepath.Join(t.TempDir(), ".env")
	content := strings.Join([]string{
		"# comment line",
		"NEO_TEST_PLAIN=hello",
		`NEO_TEST_QUOTED="quoted value"`,
		"export NEO_TEST_EXPORT=exported",
		"NEO_TEST_PRESET=from_file",
		"NEO_TEST_EMPTY=",
	}, "\n")
	if err := os.WriteFile(envFile, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}

	t.Setenv("NEO_TEST_PRESET", "from_shell")
	t.Cleanup(func() {
		_ = os.Unsetenv("NEO_TEST_PLAIN")
		_ = os.Unsetenv("NEO_TEST_QUOTED")
		_ = os.Unsetenv("NEO_TEST_EXPORT")
		_ = os.Unsetenv("NEO_TEST_EMPTY")
	})

	loadDotEnv(envFile)

	if got := os.Getenv("NEO_TEST_PLAIN"); got != "hello" {
		t.Errorf("NEO_TEST_PLAIN = %q, want hello", got)
	}
	if got := os.Getenv("NEO_TEST_QUOTED"); got != "quoted value" {
		t.Errorf("NEO_TEST_QUOTED = %q, want quoted value", got)
	}
	if got := os.Getenv("NEO_TEST_EXPORT"); got != "exported" {
		t.Errorf("NEO_TEST_EXPORT = %q, want exported", got)
	}
	if got := os.Getenv("NEO_TEST_PRESET"); got != "from_shell" {
		t.Errorf("existing shell var was overwritten: got %q, want from_shell", got)
	}
	if _, exists := os.LookupEnv("NEO_TEST_EMPTY"); exists {
		t.Errorf("empty value should not set env var")
	}
}
