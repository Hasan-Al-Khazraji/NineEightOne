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

const (
	// MaxListEntries caps the number of directory entries returned per list_dir call.
	MaxListEntries = 200
)

// ListDirTool lists directory entries (directories first, then files with sizes).
type ListDirTool struct {
	cwd string
}

// NewListDirTool constructs a list_dir tool anchored to cwd for relative paths.
func NewListDirTool(cwd string) *ListDirTool {
	return &ListDirTool{cwd: cwd}
}

func (t *ListDirTool) Name() string { return "list_dir" }

func (t *ListDirTool) Declaration() *genai.FunctionDeclaration {
	return &genai.FunctionDeclaration{
		Name:        t.Name(),
		Description: "List files and subdirectories in a directory (sorted, directories first, skips .git by default).",
		Parameters: &genai.Schema{
			Type: genai.TypeObject,
			Properties: map[string]*genai.Schema{
				"path": {
					Type:        genai.TypeString,
					Description: "Directory path to list (defaults to workspace cwd \".\").",
				},
			},
		},
	}
}

func (t *ListDirTool) Execute(ctx context.Context, args map[string]any) (map[string]any, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	rawPath, _ := argString(args, "path")
	resolved, err := resolvePath(t.cwd, rawPath)
	if err != nil {
		return nil, err
	}

	dirEntries, err := os.ReadDir(resolved)
	if err != nil {
		return nil, err
	}

	skipGit := filepath.Base(resolved) != ".git"

	type item struct {
		name  string
		isDir bool
		size  int64
	}
	items := make([]item, 0, len(dirEntries))
	for _, e := range dirEntries {
		if skipGit && e.Name() == ".git" {
			continue
		}
		var size int64
		if !e.IsDir() {
			if info, iErr := e.Info(); iErr == nil {
				size = info.Size()
			}
		}
		items = append(items, item{
			name:  e.Name(),
			isDir: e.IsDir(),
			size:  size,
		})
	}

	sort.Slice(items, func(i, j int) bool {
		if items[i].isDir != items[j].isDir {
			return items[i].isDir
		}
		return items[i].name < items[j].name
	})

	total := len(items)
	truncated := false
	if len(items) > MaxListEntries {
		items = items[:MaxListEntries]
		truncated = true
	}

	var sb strings.Builder
	for _, it := range items {
		if it.isDir {
			fmt.Fprintf(&sb, "%s/\n", it.name)
		} else {
			fmt.Fprintf(&sb, "%s (%s)\n", it.name, formatBytes(it.size))
		}
	}
	if truncated {
		fmt.Fprintf(&sb, "[showing %d of %d entries]", len(items), total)
	}

	content := strings.TrimRight(sb.String(), "\n")
	if content == "" {
		content = "(empty directory)"
	}

	return map[string]any{
		"path":          resolved,
		"total_entries": total,
		"truncated":     truncated,
		"content":       content,
	}, nil
}

func formatBytes(b int64) string {
	switch {
	case b >= 1024*1024:
		return fmt.Sprintf("%.1f MB", float64(b)/(1024*1024))
	case b >= 1024:
		return fmt.Sprintf("%.1f KB", float64(b)/1024)
	default:
		return fmt.Sprintf("%d B", b)
	}
}
