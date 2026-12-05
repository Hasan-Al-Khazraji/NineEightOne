package tools

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"google.golang.org/genai"
)

// Tool defines a single callable capability exposed to Gemini.
type Tool interface {
	Name() string
	Declaration() *genai.FunctionDeclaration
	Execute(ctx context.Context, args map[string]any) (map[string]any, error)
}

// Registry holds a deterministic, sorted set of registered tools.
type Registry struct {
	tools map[string]Tool
	order []string
}

// NewRegistry creates an empty Tool registry.
func NewRegistry() *Registry {
	return &Registry{
		tools: make(map[string]Tool),
	}
}

// NewReadOnlyRegistry registers the Loop 0 starter read-only tools (read_file, list_dir).
func NewReadOnlyRegistry(cwd string) *Registry {
	r := NewRegistry()
	r.Register(NewReadFileTool(cwd))
	r.Register(NewListDirTool(cwd))
	return r
}

// Register adds or replaces a tool in the registry.
func (r *Registry) Register(t Tool) {
	name := t.Name()
	if _, exists := r.tools[name]; !exists {
		r.order = append(r.order, name)
		sort.Strings(r.order)
	}
	r.tools[name] = t
}

// Declarations returns Gemini FunctionDeclarations in deterministic sorted order
// (preserving prompt prefix stability for KV caching).
func (r *Registry) Declarations() []*genai.Tool {
	if len(r.order) == 0 {
		return nil
	}
	decls := make([]*genai.FunctionDeclaration, 0, len(r.order))
	for _, name := range r.order {
		decls = append(decls, r.tools[name].Declaration())
	}
	return []*genai.Tool{
		{FunctionDeclarations: decls},
	}
}

// Execute dispatches a tool call by name. Context cancellation is returned as an error
// so the agent loop can distinguish user aborts from normal tool execution errors.
func (r *Registry) Execute(ctx context.Context, name string, args map[string]any) (map[string]any, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	t, ok := r.tools[name]
	if !ok {
		return map[string]any{
			"error": fmt.Sprintf("unknown tool %q", name),
		}, nil
	}
	res, err := t.Execute(ctx, args)
	if err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return map[string]any{
			"error": err.Error(),
		}, nil
	}
	return res, nil
}

// resolvePath resolves relative paths against cwd and expands a leading ~/.
// Reading outside cwd is intentionally permitted (ADR-005).
func resolvePath(cwd, raw string) (string, error) {
	p := strings.TrimSpace(raw)
	if p == "" {
		p = "."
	}
	if p == "~" || strings.HasPrefix(p, "~/") {
		home, err := os.UserHomeDir()
		if err != nil {
			return "", fmt.Errorf("resolve home directory: %w", err)
		}
		if p == "~" {
			p = home
		} else {
			p = filepath.Join(home, p[2:])
		}
	}
	if !filepath.IsAbs(p) {
		p = filepath.Join(cwd, p)
	}
	return filepath.Clean(p), nil
}

func argString(args map[string]any, key string) (string, bool) {
	if args == nil {
		return "", false
	}
	v, ok := args[key]
	if !ok || v == nil {
		return "", false
	}
	s, ok := v.(string)
	return s, ok
}

func argInt(args map[string]any, key string) (int, bool, error) {
	if args == nil {
		return 0, false, nil
	}
	v, ok := args[key]
	if !ok || v == nil {
		return 0, false, nil
	}
	switch n := v.(type) {
	case float64:
		return int(n), true, nil
	case int:
		return n, true, nil
	case int64:
		return int(n), true, nil
	case int32:
		return int(n), true, nil
	default:
		return 0, false, fmt.Errorf("parameter %q must be an integer", key)
	}
}
