// Package config reads and edits OpenArc's config.yaml.
//
// Reading mirrors the server's loader (src/server/config.py): ${VAR} and
// ${VAR:-default} references in string values are expanded from the
// environment, model entries are flattened from their nested load_config
// shape, and relative paths are resolved against the config file's directory.
//
// Writing edits the YAML document tree in place, so comments, key order and
// ${VAR} references elsewhere in the file survive `openarc add` and
// `openarc list --rm`.
package config

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"sort"
	"strings"

	"gopkg.in/yaml.v3"
)

// Config is a loaded config.yaml.
type Config struct {
	// Path is the absolute path of the config file.
	Path string
	// Warnings collects ${VAR} references that expanded to an empty string.
	Warnings []string

	doc  *yaml.Node // document node; nil when the file is missing or empty
	data map[string]any
}

// Load reads path. A missing or empty file is an empty config, not an error;
// invalid YAML or a non-mapping top level is an error, so a write can never
// clobber a file the CLI failed to understand.
func Load(path string) (*Config, error) {
	abs, err := filepath.Abs(path)
	if err != nil {
		return nil, err
	}
	c := &Config{Path: abs, data: map[string]any{}}

	raw, err := os.ReadFile(abs)
	if errors.Is(err, os.ErrNotExist) {
		return c, nil
	}
	if err != nil {
		return nil, fmt.Errorf("failed to read %s: %w", abs, err)
	}

	var doc yaml.Node
	if err := yaml.Unmarshal(raw, &doc); err != nil {
		return nil, fmt.Errorf("failed to parse %s: %w", abs, err)
	}
	if doc.Kind == 0 || len(doc.Content) == 0 || isNull(doc.Content[0]) {
		return c, nil
	}
	if doc.Content[0].Kind != yaml.MappingNode {
		return nil, fmt.Errorf("%s must contain a mapping at the top level", abs)
	}

	var decoded any
	if err := doc.Decode(&decoded); err != nil {
		return nil, fmt.Errorf("failed to decode %s: %w", abs, err)
	}
	c.doc = &doc
	c.data, _ = c.interpolate(normalize(decoded), "").(map[string]any)
	if c.data == nil {
		c.data = map[string]any{}
	}
	return c, nil
}

func isNull(n *yaml.Node) bool {
	return n.Kind == yaml.ScalarNode && n.Tag == "!!null"
}

// normalize turns map[any]any (non-string YAML keys) into map[string]any so
// every value can be JSON-encoded.
func normalize(v any) any {
	switch t := v.(type) {
	case map[string]any:
		for k, val := range t {
			t[k] = normalize(val)
		}
		return t
	case map[any]any:
		out := make(map[string]any, len(t))
		for k, val := range t {
			out[fmt.Sprint(k)] = normalize(val)
		}
		return out
	case []any:
		for i, val := range t {
			t[i] = normalize(val)
		}
		return t
	}
	return v
}

// envPattern matches ${VAR} and ${VAR:-default} inside a string scalar.
var envPattern = regexp.MustCompile(`\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}`)

// interpolate expands ${VAR} references in string values (never keys). An
// unset variable with no default becomes "" and is recorded as a warning.
func (c *Config) interpolate(v any, path string) any {
	switch t := v.(type) {
	case string:
		return envPattern.ReplaceAllStringFunc(t, func(match string) string {
			groups := envPattern.FindStringSubmatch(match)
			if val, ok := os.LookupEnv(groups[1]); ok {
				return val
			}
			if strings.Contains(match, ":-") {
				return groups[2]
			}
			where := path
			if where == "" {
				where = "<root>"
			}
			c.Warnings = append(c.Warnings,
				fmt.Sprintf("Config: ${%s} at '%s' is unset; using empty string", groups[1], where))
			return ""
		})
	case map[string]any:
		out := make(map[string]any, len(t))
		for k, val := range t {
			child := k
			if path != "" {
				child = path + "." + k
			}
			out[k] = c.interpolate(val, child)
		}
		return out
	case []any:
		out := make([]any, len(t))
		for i, val := range t {
			out[i] = c.interpolate(val, fmt.Sprintf("%s[%d]", path, i))
		}
		return out
	}
	return v
}

// Data returns the interpolated config as plain values.
func (c *Config) Data() map[string]any { return c.data }

// BaseURL is http://<server.host>:<server.port>, defaulting to localhost:8000.
func (c *Config) BaseURL() string {
	host, port := "localhost", "8000"
	if server, ok := c.data["server"].(map[string]any); ok {
		if h := fmt.Sprint(orEmpty(server["host"])); h != "" {
			host = h
		}
		if p := fmt.Sprint(orEmpty(server["port"])); p != "" && p != "0" {
			port = p
		}
	}
	return "http://" + host + ":" + port
}

func orEmpty(v any) any {
	if v == nil {
		return ""
	}
	return v
}

// ModelNames lists configured models in file order.
func (c *Config) ModelNames() []string {
	models := c.modelsNode()
	if models == nil {
		return nil
	}
	names := make([]string, 0, len(models.Content)/2)
	for i := 0; i+1 < len(models.Content); i += 2 {
		names = append(names, models.Content[i].Value)
	}
	return names
}

// HasModel reports whether models.<name> exists and is non-empty.
func (c *Config) HasModel(name string) bool {
	entry, ok := c.entry(name)
	return ok && len(entry) > 0
}

func (c *Config) entry(name string) (map[string]any, bool) {
	models, _ := c.data["models"].(map[string]any)
	entry, ok := models[name].(map[string]any)
	return entry, ok
}

// SplitEntry splits a models.<name> entry into (load fields, config blocks).
//
// The canonical shape nests load fields under load_config and keeps the
// request-default blocks (sampler_config, *_config) as siblings; any other
// sibling (runtime_config, scheduler_config) is a load field. An entry with no
// load_config mapping is the legacy flat form: all of it is load fields.
func SplitEntry(entry map[string]any, blockNames []string) (map[string]any, map[string]any) {
	load := map[string]any{}
	blocks := map[string]any{}
	nested, ok := entry["load_config"].(map[string]any)
	if !ok {
		for k, v := range entry {
			load[k] = v
		}
		return load, blocks
	}
	for k, v := range nested {
		load[k] = v
	}
	isBlock := map[string]bool{}
	for _, b := range blockNames {
		isBlock[b] = true
	}
	for k, v := range entry {
		switch {
		case k == "load_config":
		case isBlock[k]:
			blocks[k] = v
		default:
			load[k] = v
		}
	}
	return load, blocks
}

// pathKeys are load fields resolved against the config file's directory.
var pathKeys = []string{"model_path", "draft_model_path", "cache_dir"}

// ResolvePath makes p absolute by joining a relative path onto the config
// file's directory, so a config can be packaged alongside its models.
func (c *Config) ResolvePath(p string) string {
	if p == "" || filepath.IsAbs(p) {
		return p
	}
	return filepath.Clean(filepath.Join(filepath.Dir(c.Path), p))
}

func (c *Config) resolvePaths(load map[string]any) {
	for _, key := range pathKeys {
		if p, ok := load[key].(string); ok && p != "" {
			load[key] = c.ResolvePath(p)
		}
	}
}

// ModelConfig returns the flattened load fields of a model with paths
// resolved, or false when the model is not configured.
func (c *Config) ModelConfig(name string, blockNames []string) (map[string]any, bool) {
	entry, ok := c.entry(name)
	if !ok || len(entry) == 0 {
		return nil, false
	}
	load, _ := SplitEntry(entry, blockNames)
	c.resolvePaths(load)
	return load, true
}

// LoadRequest builds the POST /openarc/load body for a configured model: the
// same shape the server builds for startup models. model_name comes from the
// mapping key, which is authoritative, and the request-default blocks travel
// as model_config_blocks.
func (c *Config) LoadRequest(name string, blockNames []string) (map[string]any, bool) {
	entry, ok := c.entry(name)
	if !ok || len(entry) == 0 {
		return nil, false
	}
	load, blocks := SplitEntry(entry, blockNames)
	c.resolvePaths(load)
	load["model_name"] = name
	if len(blocks) > 0 {
		load["model_config_blocks"] = blocks
	}
	return load, true
}

// ---- writing ----

// KV is one key of an OrderedMap.
type KV struct {
	Key   string
	Value any
}

// OrderedMap marshals to a YAML mapping with keys in the given order.
type OrderedMap []KV

// MarshalYAML implements yaml.Marshaler.
func (m OrderedMap) MarshalYAML() (any, error) {
	node := &yaml.Node{Kind: yaml.MappingNode, Tag: "!!map"}
	for _, kv := range m {
		value, err := toNode(kv.Value)
		if err != nil {
			return nil, err
		}
		node.Content = append(node.Content,
			&yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: kv.Key}, value)
	}
	return node, nil
}

// toNode encodes v, sorting plain map keys so output is deterministic.
func toNode(v any) (*yaml.Node, error) {
	if m, ok := v.(map[string]any); ok {
		keys := make([]string, 0, len(m))
		for k := range m {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		ordered := make(OrderedMap, 0, len(keys))
		for _, k := range keys {
			ordered = append(ordered, KV{k, m[k]})
		}
		v = ordered
	}
	node := &yaml.Node{}
	if err := node.Encode(v); err != nil {
		return nil, err
	}
	return node, nil
}

// root returns the top-level mapping, creating the document if needed.
func (c *Config) root() *yaml.Node {
	if c.doc == nil {
		c.doc = &yaml.Node{Kind: yaml.DocumentNode, Content: []*yaml.Node{
			{Kind: yaml.MappingNode, Tag: "!!map"},
		}}
	}
	return c.doc.Content[0]
}

func mapLookup(mapping *yaml.Node, key string) (int, *yaml.Node) {
	for i := 0; i+1 < len(mapping.Content); i += 2 {
		if mapping.Content[i].Value == key {
			return i, mapping.Content[i+1]
		}
	}
	return -1, nil
}

func (c *Config) modelsNode() *yaml.Node {
	if c.doc == nil {
		return nil
	}
	_, models := mapLookup(c.root(), "models")
	if models == nil || models.Kind != yaml.MappingNode {
		return nil
	}
	return models
}

// SetModel writes models.<name> = entry, replacing an existing entry in place
// or appending a new one, then saves the file.
func (c *Config) SetModel(name string, entry OrderedMap) error {
	value, err := toNode(entry)
	if err != nil {
		return err
	}
	root := c.root()
	_, models := mapLookup(root, "models")
	if models == nil || models.Kind != yaml.MappingNode {
		fresh := &yaml.Node{Kind: yaml.MappingNode, Tag: "!!map"}
		if i, _ := mapLookup(root, "models"); i >= 0 {
			root.Content[i+1] = fresh
		} else {
			root.Content = append(root.Content,
				&yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: "models"}, fresh)
		}
		models = fresh
	}
	if i, _ := mapLookup(models, name); i >= 0 {
		models.Content[i+1] = value
	} else {
		models.Content = append(models.Content,
			&yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: name}, value)
	}
	return c.save()
}

// RemoveModel deletes models.<name> and saves. It reports false, writing
// nothing, when the model is not configured.
func (c *Config) RemoveModel(name string) (bool, error) {
	models := c.modelsNode()
	if models == nil {
		return false, nil
	}
	i, _ := mapLookup(models, name)
	if i < 0 {
		return false, nil
	}
	models.Content = append(models.Content[:i], models.Content[i+2:]...)
	return true, c.save()
}

// save writes the document back. It skips the write when the file's content
// is semantically unchanged, so a config on a read-only filesystem still works.
func (c *Config) save() error {
	var buf bytes.Buffer
	enc := yaml.NewEncoder(&buf)
	enc.SetIndent(2)
	if err := enc.Encode(c.doc); err != nil {
		return err
	}
	if err := enc.Close(); err != nil {
		return err
	}

	if existing, err := os.ReadFile(c.Path); err == nil {
		var before, after any
		if yaml.Unmarshal(existing, &before) == nil &&
			yaml.Unmarshal(buf.Bytes(), &after) == nil &&
			reflect.DeepEqual(before, after) {
			return nil
		}
	}
	if err := os.WriteFile(c.Path, buf.Bytes(), 0o644); err != nil {
		return fmt.Errorf("failed to write %s: %w", c.Path, err)
	}

	reloaded, err := Load(c.Path)
	if err != nil {
		return err
	}
	*c = *reloaded
	return nil
}
