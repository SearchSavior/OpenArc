// Package modelfiles checks model directories on disk.
package modelfiles

import (
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

// errFound stops a WalkDir early once the answer is known.
var errFound = errors.New("found")

// searchDir is path itself for a directory, or its parent for a file.
func searchDir(path string) (string, bool) {
	st, err := os.Stat(path)
	if err != nil {
		return "", false
	}
	if st.IsDir() {
		return path, true
	}
	return filepath.Dir(path), true
}

// HasOpenVINOModel reports whether path (a directory, or a file inside one)
// holds at least one "*_model.bin" and one "*_model.xml" file, at any depth.
func HasOpenVINOModel(path string) bool {
	dir, ok := searchDir(path)
	if !ok {
		return false
	}
	var hasBin, hasXML bool
	err := filepath.WalkDir(dir, func(_ string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			return nil
		}
		name := d.Name()
		hasBin = hasBin || strings.Contains(name, "_model.bin")
		hasXML = hasXML || strings.Contains(name, "_model.xml")
		if hasBin && hasXML {
			return errFound
		}
		return nil
	})
	return errors.Is(err, errFound)
}

// HasBinOrXML reports whether path holds any .bin or .xml file, at any depth.
// `openarc list prune` treats a model_path without one as stale.
func HasBinOrXML(path string) bool {
	if path == "" {
		return false
	}
	dir, ok := searchDir(path)
	if !ok {
		return false
	}
	err := filepath.WalkDir(dir, func(_ string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			return nil
		}
		switch strings.ToLower(filepath.Ext(d.Name())) {
		case ".bin", ".xml":
			return errFound
		}
		return nil
	})
	return errors.Is(err, errFound)
}

// ToolCallTypes maps a config.json architecture to the tool-call parser it
// emits. Used to fill load_config.tool_call_parser when --tool-call-parser is
// not given.
var ToolCallTypes = map[string]string{
	"MuseGlimmerForConditionalGeneration":   "museglimmer",
	"Gemma4ForConditionalGeneration":        "gemma4",
	"Gemma4UnifiedForConditionalGeneration": "gemma4",
	"Qwen3_5ForConditionalGeneration":       "qwen35",
	"Qwen3_5MoeForConditionalGeneration":    "qwen35",
}

// ResolveToolCallParser reads <modelPath>/config.json and returns the parser
// for its first recognised architecture, or "" when there is none.
func ResolveToolCallParser(modelPath string) string {
	data, err := os.ReadFile(filepath.Join(modelPath, "config.json"))
	if err != nil {
		return ""
	}
	var cfg map[string]any
	if json.Unmarshal(data, &cfg) != nil {
		return ""
	}
	var archs []string
	switch v := cfg["architectures"].(type) {
	case string:
		archs = []string{v}
	case []any:
		for _, item := range v {
			if s, ok := item.(string); ok {
				archs = append(archs, s)
			}
		}
	}
	for _, arch := range archs {
		if parser, ok := ToolCallTypes[arch]; ok {
			return parser
		}
	}
	return ""
}
