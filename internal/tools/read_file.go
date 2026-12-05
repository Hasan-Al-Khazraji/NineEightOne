package tools

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"strings"

	"google.golang.org/genai"
)

const (
	// MaxReadLines caps each read_file invocation so large files never blow up context.
	MaxReadLines = 250
	// MaxReadBytes caps serialized content bytes per read_file call (protects against minified files).
	MaxReadBytes = 64 * 1024
)

// ReadFileTool reads a text file with 1-indexed line numbers and explicit range caps.
type ReadFileTool struct {
	cwd string
}

// NewReadFileTool constructs a read_file tool anchored to cwd for relative paths.
func NewReadFileTool(cwd string) *ReadFileTool {
	return &ReadFileTool{cwd: cwd}
}

func (t *ReadFileTool) Name() string { return "read_file" }

func (t *ReadFileTool) Declaration() *genai.FunctionDeclaration {
	return &genai.FunctionDeclaration{
		Name: t.Name(),
		Description: fmt.Sprintf(
			"Read a text file with 1-indexed line numbers. Returns at most %d lines per call; "+
				"pass start_line and end_line to paginate through larger files.",
			MaxReadLines,
		),
		Parameters: &genai.Schema{
			Type: genai.TypeObject,
			Properties: map[string]*genai.Schema{
				"path": {
					Type:        genai.TypeString,
					Description: "Path to the file to read (relative to workspace cwd, or absolute).",
				},
				"start_line": {
					Type:        genai.TypeInteger,
					Description: "Optional 1-indexed first line to return (defaults to 1).",
				},
				"end_line": {
					Type:        genai.TypeInteger,
					Description: "Optional 1-indexed last line to return (inclusive; capped at start_line + 249).",
				},
			},
			Required: []string{"path"},
		},
	}
}

func (t *ReadFileTool) Execute(ctx context.Context, args map[string]any) (map[string]any, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	rawPath, ok := argString(args, "path")
	if !ok || strings.TrimSpace(rawPath) == "" {
		return nil, fmt.Errorf("missing required string parameter \"path\"")
	}
	startLine, hasStart, err := argInt(args, "start_line")
	if err != nil {
		return nil, err
	}
	endLine, hasEnd, err := argInt(args, "end_line")
	if err != nil {
		return nil, err
	}

	resolved, err := resolvePath(t.cwd, rawPath)
	if err != nil {
		return nil, err
	}

	info, err := os.Stat(resolved)
	if err != nil {
		return nil, err
	}
	if info.IsDir() {
		return nil, fmt.Errorf("%s is a directory; use list_dir instead", rawPath)
	}

	data, err := os.ReadFile(resolved)
	if err != nil {
		return nil, err
	}

	// Sniff first 8 KB for NUL bytes to avoid dumping binary blobs into context.
	sniffLen := len(data)
	if sniffLen > 8192 {
		sniffLen = 8192
	}
	if bytes.IndexByte(data[:sniffLen], 0) >= 0 {
		return nil, fmt.Errorf("%s appears to be a binary file and cannot be read as text", rawPath)
	}

	if len(data) == 0 {
		return map[string]any{
			"path":        resolved,
			"start_line":  0,
			"end_line":    0,
			"total_lines": 0,
			"truncated":   false,
			"content":     "(empty file)",
		}, nil
	}

	text := strings.ReplaceAll(string(data), "\r\n", "\n")
	lines := strings.Split(text, "\n")
	// Drop the phantom empty element caused by a normal trailing newline.
	if len(lines) > 0 && lines[len(lines)-1] == "" {
		lines = lines[:len(lines)-1]
	}
	totalLines := len(lines)

	if !hasStart || startLine < 1 {
		startLine = 1
	}
	if startLine > totalLines {
		return map[string]any{
			"path":        resolved,
			"start_line":  startLine,
			"end_line":    totalLines,
			"total_lines": totalLines,
			"truncated":   false,
			"content":     fmt.Sprintf("[start_line %d exceeds file length (%d lines)]", startLine, totalLines),
		}, nil
	}

	if !hasEnd || endLine < startLine {
		endLine = startLine + MaxReadLines - 1
	}
	if endLine > totalLines {
		endLine = totalLines
	}

	truncatedByLines := false
	if endLine-startLine+1 > MaxReadLines {
		endLine = startLine + MaxReadLines - 1
		truncatedByLines = true
	}

	var sb strings.Builder
	actualEnd := startLine - 1
	truncatedByBytes := false

	for lineNum := startLine; lineNum <= endLine; lineNum++ {
		formatted := fmt.Sprintf("%d: %s\n", lineNum, lines[lineNum-1])
		if sb.Len()+len(formatted) > MaxReadBytes && actualEnd >= startLine {
			truncatedByBytes = true
			break
		}
		if len(formatted) > MaxReadBytes {
			// Single ultra-long line: include prefix up to MaxReadBytes so we still make progress.
			sb.WriteString(formatted[:MaxReadBytes])
			sb.WriteString("... [line truncated]\n")
			actualEnd = lineNum
			truncatedByBytes = true
			break
		}
		sb.WriteString(formatted)
		actualEnd = lineNum
	}

	truncated := truncatedByLines || truncatedByBytes || actualEnd < totalLines
	if truncated {
		nextStart := actualEnd + 1
		if nextStart <= totalLines {
			fmt.Fprintf(&sb, "[showing lines %d-%d of %d; pass start_line=%d to read more]",
				startLine, actualEnd, totalLines, nextStart)
		} else {
			fmt.Fprintf(&sb, "[showing lines %d-%d of %d (truncated by byte limit)]",
				startLine, actualEnd, totalLines)
		}
	}

	return map[string]any{
		"path":        resolved,
		"start_line":  startLine,
		"end_line":    actualEnd,
		"total_lines": totalLines,
		"truncated":   truncated,
		"content":     strings.TrimRight(sb.String(), "\n"),
	}, nil
}
