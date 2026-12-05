package session

import (
	"bufio"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"google.golang.org/genai"
)

const (
	// SchemaVersion is written to every session header for forward-compatible evolution.
	SchemaVersion = 1

	// RecordTypeSession marks the line-1 metadata header of a session .jsonl file.
	RecordTypeSession = "session"
	// RecordTypeMessage marks a conversation tree node in a session .jsonl file.
	RecordTypeMessage = "message"
)

// Usage tracks per-turn token counts and Gemini KV-cache hit telemetry.
type Usage struct {
	PromptTokens  int32 `json:"prompt_tokens,omitempty"`
	CachedTokens  int32 `json:"cached_tokens,omitempty"`
	ThoughtTokens int32 `json:"thought_tokens,omitempty"`
	OutputTokens  int32 `json:"output_tokens,omitempty"`
	TotalTokens   int32 `json:"total_tokens,omitempty"`
}

// UsageFromGenAI converts SDK usage metadata into our serializable Usage struct.
func UsageFromGenAI(m *genai.GenerateContentResponseUsageMetadata) *Usage {
	if m == nil {
		return nil
	}
	return &Usage{
		PromptTokens:  m.PromptTokenCount,
		CachedTokens:  m.CachedContentTokenCount,
		ThoughtTokens: m.ThoughtsTokenCount,
		OutputTokens:  m.CandidatesTokenCount,
		TotalTokens:   m.TotalTokenCount,
	}
}

// CacheHitPct returns the percentage of prompt tokens served from Gemini's prefix cache.
func (u *Usage) CacheHitPct() float64 {
	if u == nil || u.PromptTokens <= 0 {
		return 0
	}
	return (float64(u.CachedTokens) / float64(u.PromptTokens)) * 100.0
}

// Header is line 1 of every session .jsonl file (type: "session").
type Header struct {
	Type          string    `json:"type"`
	SchemaVersion int       `json:"schema_version"`
	SessionID     string    `json:"session_id"`
	CWD           string    `json:"cwd"`
	Model         string    `json:"model"`
	CreatedAt     time.Time `json:"created_at"`
}

// MessageNode is an append-only tree node representing a single wire Content turn (type: "message").
// ID and ParentID live exclusively in the storage envelope and are never sent to Gemini.
type MessageNode struct {
	Type      string         `json:"type"`
	ID        string         `json:"id"`
	ParentID  string         `json:"parent_id,omitempty"`
	Timestamp time.Time      `json:"ts"`
	Content   *genai.Content `json:"content"`
	Usage     *Usage         `json:"usage,omitempty"`
	LatencyMs int64          `json:"latency_ms,omitempty"`
	Aborted   bool           `json:"aborted,omitempty"`
}

type recordEnvelope struct {
	Type string `json:"type"`
}

// Tree manages an append-only parent-pointer JSONL session file.
type Tree struct {
	mu         sync.Mutex
	path       string
	header     Header
	nodes      map[string]*MessageNode
	order      []string
	activeLeaf string
}

// DefaultDir returns ~/.neo/sessions.
func DefaultDir() (string, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", fmt.Errorf("resolve home directory: %w", err)
	}
	return filepath.Join(home, ".neo", "sessions"), nil
}

// Create initializes a new append-only JSONL session file in dir and writes its header.
func Create(dir, cwd, model string) (*Tree, error) {
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, fmt.Errorf("create session dir: %w", err)
	}
	now := time.Now().UTC()
	sessionID := fmt.Sprintf("%s-%s", now.Format("20060102-150405"), randomHex(4))
	path := filepath.Join(dir, sessionID+".jsonl")

	header := Header{
		Type:          RecordTypeSession,
		SchemaVersion: SchemaVersion,
		SessionID:     sessionID,
		CWD:           cwd,
		Model:         model,
		CreatedAt:     now,
	}

	if err := appendJSONLine(path, header); err != nil {
		return nil, fmt.Errorf("write session header: %w", err)
	}

	return &Tree{
		path:   path,
		header: header,
		nodes:  make(map[string]*MessageNode),
	}, nil
}

// Open loads an existing session .jsonl file and reconstructs its in-memory node index.
func Open(path string) (*Tree, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open session %s: %w", path, err)
	}
	defer f.Close()

	tree := &Tree{
		path:  path,
		nodes: make(map[string]*MessageNode),
	}

	reader := bufio.NewReaderSize(f, 64*1024)
	lineNum := 0
	var hasHeader bool

	for {
		line, err := reader.ReadBytes('\n')
		if len(line) > 0 {
			lineNum++
			trimmed := strings.TrimSpace(string(line))
			if trimmed != "" {
				var env recordEnvelope
				if uErr := json.Unmarshal([]byte(trimmed), &env); uErr != nil {
					return nil, fmt.Errorf("session %s line %d: parse envelope: %w", path, lineNum, uErr)
				}
				switch env.Type {
				case RecordTypeSession:
					var h Header
					if uErr := json.Unmarshal([]byte(trimmed), &h); uErr != nil {
						return nil, fmt.Errorf("session %s line %d: parse header: %w", path, lineNum, uErr)
					}
					tree.header = h
					hasHeader = true
				case RecordTypeMessage:
					var node MessageNode
					if uErr := json.Unmarshal([]byte(trimmed), &node); uErr != nil {
						return nil, fmt.Errorf("session %s line %d: parse message: %w", path, lineNum, uErr)
					}
					if node.ID == "" {
						return nil, fmt.Errorf("session %s line %d: message missing id", path, lineNum)
					}
					tree.nodes[node.ID] = &node
					tree.order = append(tree.order, node.ID)
					tree.activeLeaf = node.ID
				default:
					// Unknown future record types (e.g. Loop 3 compaction/meta) are tolerated cleanly.
				}
			}
		}
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, fmt.Errorf("read session %s: %w", path, err)
		}
	}

	if !hasHeader {
		return nil, fmt.Errorf("session %s missing session header record", path)
	}
	return tree, nil
}

// FindSession resolves a session file in dir.
// If idPrefix is non-empty, it finds the unique session whose ID starts with idPrefix.
// Otherwise, it returns the most recently modified session matching cwd (falling back to latest overall).
func FindSession(dir, cwd, idPrefix string) (string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		if os.IsNotExist(err) {
			return "", fmt.Errorf("no sessions found in %s", dir)
		}
		return "", fmt.Errorf("list sessions in %s: %w", dir, err)
	}

	type candidate struct {
		path    string
		id      string
		modTime time.Time
	}
	var all []candidate
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".jsonl") {
			continue
		}
		info, iErr := e.Info()
		if iErr != nil {
			continue
		}
		id := strings.TrimSuffix(e.Name(), ".jsonl")
		all = append(all, candidate{
			path:    filepath.Join(dir, e.Name()),
			id:      id,
			modTime: info.ModTime(),
		})
	}
	if len(all) == 0 {
		return "", fmt.Errorf("no sessions found in %s", dir)
	}

	sort.Slice(all, func(i, j int) bool {
		return all[i].modTime.After(all[j].modTime)
	})

	if idPrefix != "" {
		var matches []candidate
		for _, c := range all {
			if strings.HasPrefix(c.id, idPrefix) {
				matches = append(matches, c)
			}
		}
		switch len(matches) {
		case 0:
			return "", fmt.Errorf("no session matching prefix %q in %s", idPrefix, dir)
		case 1:
			return matches[0].path, nil
		default:
			var ids []string
			for _, m := range matches {
				ids = append(ids, m.id)
			}
			return "", fmt.Errorf("ambiguous session prefix %q matches: %s", idPrefix, strings.Join(ids, ", "))
		}
	}

	// Prefer the latest session created in the current working directory.
	if cwd != "" {
		for _, c := range all {
			if h, hErr := readHeaderOnly(c.path); hErr == nil && h.CWD == cwd {
				return c.path, nil
			}
		}
	}
	return all[0].path, nil
}

func readHeaderOnly(path string) (*Header, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	reader := bufio.NewReaderSize(f, 4096)
	line, err := reader.ReadBytes('\n')
	if err != nil && !errors.Is(err, io.EOF) {
		return nil, err
	}
	var h Header
	if err := json.Unmarshal(line, &h); err != nil {
		return nil, err
	}
	if h.Type != RecordTypeSession {
		return nil, fmt.Errorf("not a session header")
	}
	return &h, nil
}

// Header returns the session metadata header.
func (t *Tree) Header() Header {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.header
}

// Path returns the backing .jsonl file path.
func (t *Tree) Path() string {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.path
}

// ActiveLeaf returns the ID of the current active leaf node (empty for a new session).
func (t *Tree) ActiveLeaf() string {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.activeLeaf
}

// SetActiveLeaf moves the in-memory active leaf pointer (e.g. for step-0 abort rollback or rewind).
// Pass "" to reset to an empty root.
func (t *Tree) SetActiveLeaf(id string) error {
	t.mu.Lock()
	defer t.mu.Unlock()
	if id != "" {
		if _, ok := t.nodes[id]; !ok {
			return fmt.Errorf("node %q not found in session", id)
		}
	}
	t.activeLeaf = id
	return nil
}

// NodeCount returns the total number of message nodes persisted in the session file.
func (t *Tree) NodeCount() int {
	t.mu.Lock()
	defer t.mu.Unlock()
	return len(t.nodes)
}

// Append writes a new immutable MessageNode to the .jsonl file, fsyncs it, and advances ActiveLeaf.
func (t *Tree) Append(parentID string, content *genai.Content, usage *Usage, latencyMs int64, aborted bool) (*MessageNode, error) {
	t.mu.Lock()
	defer t.mu.Unlock()

	if content == nil {
		return nil, errors.New("cannot append nil content")
	}
	if parentID != "" {
		if _, ok := t.nodes[parentID]; !ok {
			return nil, fmt.Errorf("parent node %q not found", parentID)
		}
	}

	node := &MessageNode{
		Type:      RecordTypeMessage,
		ID:        "msg_" + randomHex(6),
		ParentID:  parentID,
		Timestamp: time.Now().UTC(),
		Content:   content,
		Usage:     usage,
		LatencyMs: latencyMs,
		Aborted:   aborted,
	}

	if err := appendJSONLine(t.path, node); err != nil {
		return nil, fmt.Errorf("append message node: %w", err)
	}

	t.nodes[node.ID] = node
	t.order = append(t.order, node.ID)
	t.activeLeaf = node.ID
	return node, nil
}

// Ancestors walks parent pointers from leafID back to the root and returns nodes in chronological order.
func (t *Tree) Ancestors(leafID string) ([]*MessageNode, error) {
	t.mu.Lock()
	defer t.mu.Unlock()

	if leafID == "" {
		return nil, nil
	}

	var reversed []*MessageNode
	seen := make(map[string]bool)
	curr := leafID
	for curr != "" {
		if seen[curr] {
			return nil, fmt.Errorf("cycle detected at node %q", curr)
		}
		seen[curr] = true

		node, ok := t.nodes[curr]
		if !ok {
			return nil, fmt.Errorf("broken parent link: node %q not found", curr)
		}
		reversed = append(reversed, node)
		curr = node.ParentID
	}

	// Reverse in place to chronological (root -> leaf) order.
	for i, j := 0, len(reversed)-1; i < j; i, j = i+1, j-1 {
		reversed[i], reversed[j] = reversed[j], reversed[i]
	}
	return reversed, nil
}

// BuildWireContents projects the ancestor path ending at leafID into a Gemini-ready []*genai.Content slice.
// It preserves all Part fields (including Thought and ThoughtSignature) verbatim, and coalesces
// consecutive RoleUser nodes (which can happen when a user sends a new prompt immediately after a
// mid-tool or step-k>=1 stream abort) so strict user/model alternation holds on AI Studio & Vertex AI.
func (t *Tree) BuildWireContents(leafID string) ([]*genai.Content, error) {
	ancestors, err := t.Ancestors(leafID)
	if err != nil {
		return nil, err
	}
	if len(ancestors) == 0 {
		return nil, nil
	}

	out := make([]*genai.Content, 0, len(ancestors))
	for _, node := range ancestors {
		if node.Content == nil {
			continue
		}
		role := node.Content.Role
		if role == "" {
			role = genai.RoleUser
		}
		parts := make([]*genai.Part, 0, len(node.Content.Parts))
		for _, p := range node.Content.Parts {
			if p != nil && partHasWireData(p) {
				parts = append(parts, p)
			}
		}
		if len(parts) == 0 {
			continue
		}

		if len(out) > 0 && role == genai.RoleUser && out[len(out)-1].Role == genai.RoleUser {
			out[len(out)-1].Parts = append(out[len(out)-1].Parts, parts...)
			continue
		}
		out = append(out, &genai.Content{
			Role:  role,
			Parts: parts,
		})
	}
	return out, nil
}

func partHasWireData(p *genai.Part) bool {
	return p.Text != "" ||
		p.FunctionCall != nil ||
		p.FunctionResponse != nil ||
		p.InlineData != nil ||
		p.FileData != nil ||
		p.ExecutableCode != nil ||
		p.CodeExecutionResult != nil ||
		p.ToolCall != nil ||
		p.ToolResponse != nil
}

func appendJSONLine(path string, v any) error {
	data, err := json.Marshal(v)
	if err != nil {
		return err
	}
	data = append(data, '\n')

	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		return err
	}
	defer f.Close()

	if _, err := f.Write(data); err != nil {
		return err
	}
	return f.Sync()
}

func randomHex(nBytes int) string {
	b := make([]byte, nBytes)
	if _, err := rand.Read(b); err != nil {
		// Fallback to monotonic timestamp entropy only if crypto/rand fails.
		return fmt.Sprintf("%x", time.Now().UnixNano())
	}
	return hex.EncodeToString(b)
}
