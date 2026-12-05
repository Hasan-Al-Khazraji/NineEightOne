package main

import (
	"bufio"
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/Hasan-Al-Khazraji/NineEightOne/internal/agent"
	"github.com/Hasan-Al-Khazraji/NineEightOne/internal/provider"
	"github.com/Hasan-Al-Khazraji/NineEightOne/internal/session"
	"github.com/Hasan-Al-Khazraji/NineEightOne/internal/tools"
	"google.golang.org/genai"
)

const (
	defaultModel = "gemini-3.5-flash-lite"

	ansiReset  = "\033[0m"
	ansiDim    = "\033[2m"
	ansiItalic = "\033[2;3m"
	ansiCyan   = "\033[36m"
	ansiGreen  = "\033[32m"
	ansiYellow = "\033[33m"
	ansiRed    = "\033[31m"
)

// optionalStringFlag supports both bare `--resume` (sets enabled=true, value="")
// and `--resume=<id-prefix>` without eating a following positional prompt argument.
type optionalStringFlag struct {
	set   bool
	value string
}

func (f *optionalStringFlag) String() string { return f.value }
func (f *optionalStringFlag) IsBoolFlag() bool {
	return true
}
func (f *optionalStringFlag) Set(s string) error {
	f.set = true
	if s == "true" {
		f.value = ""
		return nil
	}
	if s == "false" {
		f.set = false
		f.value = ""
		return nil
	}
	f.value = s
	return nil
}

func main() {
	os.Exit(run(os.Args[1:]))
}

func run(args []string) int {
	loadDotEnv(".env")

	defaultDir, err := session.DefaultDir()
	if err != nil {
		fmt.Fprintf(os.Stderr, "neo: %v\n", err)
		return 1
	}

	envModel := strings.TrimSpace(os.Getenv("NEO_MODEL"))
	if envModel == "" {
		envModel = defaultModel
	}

	fs := flag.NewFlagSet("neo", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)

	var (
		modelFlag      = fs.String("model", envModel, "Gemini model ID (overrides NEO_MODEL)")
		thinkingFlag   = fs.String("thinking", "on", "Thinking mode: on, off, minimal, low, medium, high, xhigh, or token budget integer")
		sessionIDFlag  = fs.String("session", "", "Resume a specific session by ID prefix")
		sessionDirFlag = fs.String("session-dir", defaultDir, "Directory for append-only .jsonl session trees")
		maxStepsFlag   = fs.Int("max-steps", agent.DefaultMaxSteps, "Maximum model/tool steps per user prompt")
		vertexFlag     = fs.Bool("vertex", false, "Use Vertex AI (GCP ADC + GOOGLE_CLOUD_PROJECT + GOOGLE_CLOUD_LOCATION)")
		noColorFlag    = fs.Bool("no-color", false, "Disable ANSI color output")
		resumeFlag     optionalStringFlag
	)
	fs.Var(&resumeFlag, "resume", "Resume latest session for cwd (or --resume=<id-prefix>)")

	fs.Usage = func() {
		fmt.Fprintf(os.Stderr, "NineEightOne (neo) — Gemini-native coding agent harness\n\n")
		fmt.Fprintf(os.Stderr, "Usage:\n  neo [flags]               Start interactive REPL\n  neo [flags] \"prompt\"      Run a single prompt\n\nFlags:\n")
		fs.PrintDefaults()
	}

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}

	includeThoughts, thinkingBudget, thinkingLevel, err := parseThinking(*thinkingFlag)
	if err != nil {
		fmt.Fprintf(os.Stderr, "neo: invalid --thinking %q: %v\n", *thinkingFlag, err)
		return 2
	}

	cwd, err := os.Getwd()
	if err != nil {
		fmt.Fprintf(os.Stderr, "neo: resolve cwd: %v\n", err)
		return 1
	}

	useColor := !*noColorFlag && os.Getenv("NO_COLOR") == "" && isTerminal(os.Stdout)

	initCtx := context.Background()
	prov, err := provider.NewGeminiProvider(initCtx, provider.GeminiConfig{
		UseVertexAI: *vertexFlag,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "neo: %v\n", err)
		return 1
	}

	var tree *session.Tree
	resumePrefix := strings.TrimSpace(*sessionIDFlag)
	if resumePrefix == "" && resumeFlag.set {
		resumePrefix = strings.TrimSpace(resumeFlag.value)
	}
	shouldResume := resumeFlag.set || resumePrefix != ""

	if shouldResume {
		sessionPath, fErr := session.FindSession(*sessionDirFlag, cwd, resumePrefix)
		if fErr != nil {
			fmt.Fprintf(os.Stderr, "neo: resume failed: %v\n", fErr)
			return 1
		}
		tree, err = session.Open(sessionPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "neo: %v\n", err)
			return 1
		}
	} else {
		tree, err = session.Create(*sessionDirFlag, cwd, *modelFlag)
		if err != nil {
			fmt.Fprintf(os.Stderr, "neo: %v\n", err)
			return 1
		}
	}

	renderer := newTerminalRenderer(os.Stdout, useColor)
	ag, err := agent.New(agent.Config{
		Provider:          prov,
		Session:           tree,
		Tools:             tools.NewReadOnlyRegistry(cwd),
		Model:             *modelFlag,
		SystemInstruction: agent.DefaultSystemPrompt(cwd),
		IncludeThoughts:   includeThoughts,
		ThinkingBudget:    thinkingBudget,
		ThinkingLevel:     thinkingLevel,
		MaxSteps:          *maxStepsFlag,
		Callbacks:         renderer.callbacks(),
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "neo: %v\n", err)
		return 1
	}

	// Signal management: Ctrl+C cancels only the active turn context.
	var (
		cancelMu     sync.Mutex
		activeCancel context.CancelFunc
	)
	setActiveCancel := func(fn context.CancelFunc) {
		cancelMu.Lock()
		activeCancel = fn
		cancelMu.Unlock()
	}
	cancelActive := func() bool {
		cancelMu.Lock()
		fn := activeCancel
		cancelMu.Unlock()
		if fn != nil {
			fn()
			return true
		}
		return false
	}

	sigCh := make(chan os.Signal, 2)
	signal.Notify(sigCh, os.Interrupt)
	defer signal.Stop(sigCh)

	positional := fs.Args()
	if len(positional) > 0 {
		// One-shot mode: `neo "explain main.go"`
		prompt := strings.Join(positional, " ")
		ctx, cancel := context.WithCancel(context.Background())
		setActiveCancel(cancel)

		go func() {
			<-sigCh
			cancel()
		}()

		err := ag.RunTurn(ctx, prompt)
		cancel()
		setActiveCancel(nil)
		renderer.finishTurn()

		fmt.Fprintf(os.Stderr, "%s\n", renderer.dim(fmt.Sprintf("session: %s (%s)", tree.Header().SessionID, tree.Path())))

		if errors.Is(err, context.Canceled) {
			return 130
		}
		if err != nil {
			fmt.Fprintf(os.Stderr, "%s\n", renderer.colorize(ansiRed, "error: "+err.Error()))
			return 1
		}
		return 0
	}

	// Interactive REPL mode.
	statusTag := "new"
	if shouldResume {
		statusTag = fmt.Sprintf("resumed, %d nodes", tree.NodeCount())
	}
	fmt.Printf("%s\n", renderer.colorize(ansiCyan,
		fmt.Sprintf("neo (9.81 m/s²) | model: %s (%s) | session: %s (%s)",
			*modelFlag, prov.BackendName(), tree.Header().SessionID, statusTag)))
	fmt.Printf("%s\n\n", renderer.dim(fmt.Sprintf("cwd: %s | log: %s | /help for commands", cwd, tree.Path())))

	type lineResult struct {
		text string
		err  error
	}
	lineCh := make(chan lineResult)
	go func() {
		reader := bufio.NewReader(os.Stdin)
		for {
			line, rErr := reader.ReadString('\n')
			if rErr != nil {
				if len(line) > 0 {
					lineCh <- lineResult{text: line}
				}
				lineCh <- lineResult{err: rErr}
				return
			}
			lineCh <- lineResult{text: line}
		}
	}()

	var lastIdleInterrupt time.Time

	for {
		fmt.Print(renderer.colorize(ansiGreen, "neo> "))

		var input string
		waiting := true
		for waiting {
			select {
			case <-sigCh:
				now := time.Now()
				if !lastIdleInterrupt.IsZero() && now.Sub(lastIdleInterrupt) < 2*time.Second {
					fmt.Println()
					return 0
				}
				lastIdleInterrupt = now
				fmt.Printf("\n%s\n", renderer.dim("(press Ctrl+C again or Ctrl+D to exit)"))
				fmt.Print(renderer.colorize(ansiGreen, "neo> "))
			case res := <-lineCh:
				if res.err != nil {
					if errors.Is(res.err, io.EOF) {
						fmt.Println()
						return 0
					}
					fmt.Fprintf(os.Stderr, "\nneo: read stdin: %v\n", res.err)
					return 1
				}
				input = strings.TrimSpace(res.text)
				waiting = false
			}
		}

		if input == "" {
			continue
		}
		if handled, exit := handleSlashCommand(input, tree, renderer); handled {
			if exit {
				return 0
			}
			continue
		}

		turnCtx, cancel := context.WithCancel(context.Background())
		setActiveCancel(cancel)

		turnDone := make(chan error, 1)
		go func() {
			turnDone <- ag.RunTurn(turnCtx, input)
		}()

		var turnErr error
		running := true
		for running {
			select {
			case <-sigCh:
				cancelActive()
			case turnErr = <-turnDone:
				running = false
			}
		}

		cancel()
		setActiveCancel(nil)
		renderer.finishTurn()

		if turnErr != nil && !errors.Is(turnErr, context.Canceled) {
			fmt.Fprintf(os.Stderr, "%s\n", renderer.colorize(ansiRed, "error: "+turnErr.Error()))
		}
		fmt.Println()
	}
}

func handleSlashCommand(input string, tree *session.Tree, r *terminalRenderer) (handled bool, exit bool) {
	switch strings.ToLower(input) {
	case "/quit", "/exit", "exit":
		return true, true
	case "/session":
		fmt.Printf("%s\n", r.dim(fmt.Sprintf("session: %s | leaf: %s | nodes: %d | path: %s",
			tree.Header().SessionID, tree.ActiveLeaf(), tree.NodeCount(), tree.Path())))
		return true, false
	case "/help":
		fmt.Printf("%s\n", r.dim("Commands: /session (show session tree info), /quit or Ctrl+D (exit). Press Ctrl+C mid-turn to abort cleanly."))
		return true, false
	default:
		return false, false
	}
}

func parseThinking(raw string) (includeThoughts bool, budget *int32, level genai.ThinkingLevel, err error) {
	v := strings.TrimSpace(strings.ToLower(raw))
	switch v {
	case "", "on", "default":
		return true, nil, "", nil
	case "off", "none":
		zero := int32(0)
		return false, &zero, "", nil
	case "minimal":
		return true, nil, genai.ThinkingLevelMinimal, nil
	case "low":
		return true, nil, genai.ThinkingLevelLow, nil
	case "medium":
		return true, nil, genai.ThinkingLevelMedium, nil
	case "high":
		return true, nil, genai.ThinkingLevelHigh, nil
	case "xhigh":
		return true, nil, genai.ThinkingLevelXhigh, nil
	default:
		n, convErr := strconv.Atoi(v)
		if convErr != nil || n < 0 {
			return false, nil, "", fmt.Errorf("expected on, off, minimal, low, medium, high, xhigh, or non-negative integer")
		}
		b := int32(n)
		return n > 0, &b, "", nil
	}
}

type renderMode int

const (
	modeIdle renderMode = iota
	modeThought
	modeText
)

type terminalRenderer struct {
	mu       sync.Mutex
	w        io.Writer
	useColor bool
	mode     renderMode
	atLine   bool
}

func newTerminalRenderer(w io.Writer, useColor bool) *terminalRenderer {
	return &terminalRenderer{
		w:        w,
		useColor: useColor,
		mode:     modeIdle,
		atLine:   true,
	}
}

func (r *terminalRenderer) colorize(code, s string) string {
	if !r.useColor {
		return s
	}
	return code + s + ansiReset
}

func (r *terminalRenderer) dim(s string) string {
	return r.colorize(ansiDim, s)
}

func (r *terminalRenderer) callbacks() agent.Callbacks {
	return agent.Callbacks{
		OnThoughtDelta:  r.onThoughtDelta,
		OnTextDelta:     r.onTextDelta,
		OnToolStart:     r.onToolStart,
		OnToolEnd:       r.onToolEnd,
		OnTurnTelemetry: r.onTelemetry,
		OnAborted:       r.onAborted,
	}
}

func (r *terminalRenderer) onThoughtDelta(text string) {
	r.mu.Lock()
	defer r.mu.Unlock()

	if r.mode != modeThought {
		if !r.atLine {
			fmt.Fprintln(r.w)
		}
		fmt.Fprintf(r.w, "%s\n", r.colorize(ansiDim, "thought:"))
		r.mode = modeThought
		r.atLine = true
	}
	if r.useColor {
		fmt.Fprintf(r.w, "%s%s%s", ansiItalic, text, ansiReset)
	} else {
		fmt.Fprint(r.w, text)
	}
	r.atLine = strings.HasSuffix(text, "\n")
}

func (r *terminalRenderer) onTextDelta(text string) {
	r.mu.Lock()
	defer r.mu.Unlock()

	if r.mode == modeThought {
		if !r.atLine {
			fmt.Fprintln(r.w)
		}
		fmt.Fprintln(r.w)
		r.atLine = true
	}
	r.mode = modeText
	fmt.Fprint(r.w, text)
	r.atLine = strings.HasSuffix(text, "\n")
}

func (r *terminalRenderer) onToolStart(fc *genai.FunctionCall) {
	r.mu.Lock()
	defer r.mu.Unlock()

	if !r.atLine {
		fmt.Fprintln(r.w)
	}
	r.mode = modeIdle
	fmt.Fprintf(r.w, "%s\n", r.colorize(ansiCyan, fmt.Sprintf("→ %s(%s)", fc.Name, formatArgs(fc.Args))))
	r.atLine = true
}

func (r *terminalRenderer) onToolEnd(fc *genai.FunctionCall, resp map[string]any, aborted bool) {
	r.mu.Lock()
	defer r.mu.Unlock()

	if !r.atLine {
		fmt.Fprintln(r.w)
	}
	r.mode = modeIdle
	if aborted {
		fmt.Fprintf(r.w, "%s\n", r.colorize(ansiYellow, fmt.Sprintf("✗ %s (aborted by user)", fc.Name)))
		r.atLine = true
		return
	}
	if errMsg, ok := resp["error"]; ok && errMsg != nil {
		fmt.Fprintf(r.w, "%s\n", r.colorize(ansiRed, fmt.Sprintf("✗ %s: %v", fc.Name, errMsg)))
		r.atLine = true
		return
	}
	fmt.Fprintf(r.w, "%s\n", r.dim(fmt.Sprintf("✓ %s %s", fc.Name, summarizeToolResult(fc.Name, resp))))
	r.atLine = true
}

func (r *terminalRenderer) onTelemetry(step int, usage *session.Usage, latencyMs int64) {
	r.mu.Lock()
	defer r.mu.Unlock()

	if !r.atLine {
		fmt.Fprintln(r.w)
	}
	r.mode = modeIdle
	secs := float64(latencyMs) / 1000.0
	if usage == nil {
		fmt.Fprintf(r.w, "%s\n", r.dim(fmt.Sprintf("[step %d | %.2fs]", step, secs)))
		r.atLine = true
		return
	}
	fmt.Fprintf(r.w, "%s\n", r.dim(fmt.Sprintf(
		"[step %d | in: %s (cached: %s / %.0f%%) | thought: %s | out: %s | %.2fs]",
		step,
		formatInt(usage.PromptTokens),
		formatInt(usage.CachedTokens),
		usage.CacheHitPct(),
		formatInt(usage.ThoughtTokens),
		formatInt(usage.OutputTokens),
		secs,
	)))
	r.atLine = true
}

func (r *terminalRenderer) onAborted(reason string) {
	r.mu.Lock()
	defer r.mu.Unlock()

	if !r.atLine {
		fmt.Fprintln(r.w)
	}
	r.mode = modeIdle
	fmt.Fprintf(r.w, "%s\n", r.colorize(ansiYellow, "[aborted: "+reason+"]"))
	r.atLine = true
}

func (r *terminalRenderer) finishTurn() {
	r.mu.Lock()
	defer r.mu.Unlock()
	if !r.atLine {
		fmt.Fprintln(r.w)
		r.atLine = true
	}
	r.mode = modeIdle
}

func formatArgs(args map[string]any) string {
	if len(args) == 0 {
		return ""
	}
	keys := make([]string, 0, len(args))
	for k := range args {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	parts := make([]string, 0, len(keys))
	for _, k := range keys {
		parts = append(parts, fmt.Sprintf("%s=%v", k, args[k]))
	}
	return strings.Join(parts, ", ")
}

func summarizeToolResult(name string, resp map[string]any) string {
	switch name {
	case "read_file":
		if start, ok1 := resp["start_line"]; ok1 {
			if end, ok2 := resp["end_line"]; ok2 {
				if total, ok3 := resp["total_lines"]; ok3 {
					return fmt.Sprintf("(lines %v-%v of %v)", start, end, total)
				}
			}
		}
	case "list_dir":
		if total, ok := resp["total_entries"]; ok {
			return fmt.Sprintf("(%v entries)", total)
		}
	}
	return "(ok)"
}

func formatInt(n int32) string {
	s := strconv.FormatInt(int64(n), 10)
	if len(s) <= 3 {
		return s
	}
	var out []byte
	rem := len(s) % 3
	if rem > 0 {
		out = append(out, s[:rem]...)
	}
	for i := rem; i < len(s); i += 3 {
		if len(out) > 0 {
			out = append(out, ',')
		}
		out = append(out, s[i:i+3]...)
	}
	return string(out)
}

func isTerminal(f *os.File) bool {
	info, err := f.Stat()
	if err != nil {
		return false
	}
	return (info.Mode() & os.ModeCharDevice) != 0
}
