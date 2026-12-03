package config

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

var blocks = []string{"sampler_config", "kokoro_config"}

func write(t *testing.T, body string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "config.yaml")
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func load(t *testing.T, path string) *Config {
	t.Helper()
	c, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func TestLoadMissingAndEmptyAreEmpty(t *testing.T) {
	c := load(t, filepath.Join(t.TempDir(), "nope.yaml"))
	if len(c.Data()) != 0 || len(c.ModelNames()) != 0 {
		t.Fatal("missing file should be empty")
	}
	c = load(t, write(t, ""))
	if len(c.Data()) != 0 {
		t.Fatal("empty file should be empty")
	}
}

func TestLoadRejectsInvalid(t *testing.T) {
	if _, err := Load(write(t, "a: [unclosed")); err == nil {
		t.Fatal("invalid YAML accepted")
	}
	if _, err := Load(write(t, "- just\n- a\n- list\n")); err == nil {
		t.Fatal("non-mapping top level accepted")
	}
}

func TestInterpolation(t *testing.T) {
	t.Setenv("MY_MODELS", "a,b")
	os.Unsetenv("OPENARC_TEST_UNSET")
	c := load(t, write(t, `
startup_models: ${MY_MODELS}
fallback: ${OPENARC_TEST_UNSET:-x,y}
emptydefault: "${OPENARC_TEST_UNSET:-}"
missing: "pre-${OPENARC_TEST_UNSET}-post"
nested:
  list: ["${MY_MODELS}"]
${MY_MODELS}: key-not-expanded
`))
	d := c.Data()
	if d["startup_models"] != "a,b" || d["fallback"] != "x,y" || d["emptydefault"] != "" {
		t.Fatalf("bad interpolation: %#v", d)
	}
	if d["missing"] != "pre--post" {
		t.Fatalf("unset var: %#v", d["missing"])
	}
	if got := d["nested"].(map[string]any)["list"].([]any)[0]; got != "a,b" {
		t.Fatalf("nested: %#v", got)
	}
	if d["${MY_MODELS}"] != "key-not-expanded" {
		t.Fatal("keys must not be expanded")
	}
	if len(c.Warnings) != 1 || !strings.Contains(c.Warnings[0], "'missing'") {
		t.Fatalf("warnings: %#v", c.Warnings)
	}
}

func TestBaseURL(t *testing.T) {
	if got := load(t, write(t, "")).BaseURL(); got != "http://localhost:8000" {
		t.Fatal(got)
	}
	if got := load(t, write(t, "server:\n  host: 10.0.0.2\n  port: 9000\n")).BaseURL(); got != "http://10.0.0.2:9000" {
		t.Fatal(got)
	}
	if got := load(t, write(t, "server:\n  host:\n  port:\n")).BaseURL(); got != "http://localhost:8000" {
		t.Fatal(got)
	}
}

const nested = `
models:
  zeta:
    load_config:
      model_name: ignored
      model_path: rel/model
      cache_dir: /abs/cache
      model_type: llm
    runtime_config:
      CACHE_DIR: /c
    sampler_config:
      temperature: 0.7
  alpha:
    model_path: flat
    device: CPU
  empty: {}
`

func TestModelNamesKeepFileOrder(t *testing.T) {
	c := load(t, write(t, nested))
	if got := c.ModelNames(); !reflect.DeepEqual(got, []string{"zeta", "alpha", "empty"}) {
		t.Fatal(got)
	}
	if c.HasModel("empty") || !c.HasModel("alpha") || c.HasModel("nope") {
		t.Fatal("HasModel")
	}
}

func TestModelConfigFlattensAndResolves(t *testing.T) {
	path := write(t, nested)
	c := load(t, path)
	dir := filepath.Dir(path)

	got, ok := c.ModelConfig("zeta", blocks)
	if !ok {
		t.Fatal("zeta missing")
	}
	want := map[string]any{
		"model_name":     "ignored",
		"model_path":     filepath.Join(dir, "rel", "model"),
		"cache_dir":      "/abs/cache",
		"model_type":     "llm",
		"runtime_config": map[string]any{"CACHE_DIR": "/c"},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %#v", got)
	}

	flat, _ := c.ModelConfig("alpha", blocks)
	if flat["model_path"] != filepath.Join(dir, "flat") || flat["device"] != "CPU" {
		t.Fatalf("flat: %#v", flat)
	}
	if _, ok := c.ModelConfig("empty", blocks); ok {
		t.Fatal("empty entry should not resolve")
	}
}

func TestLoadRequestInjectsNameAndBlocks(t *testing.T) {
	c := load(t, write(t, nested))
	req, ok := c.LoadRequest("zeta", blocks)
	if !ok {
		t.Fatal("zeta missing")
	}
	if req["model_name"] != "zeta" {
		t.Fatalf("model_name: %v", req["model_name"])
	}
	wantBlocks := map[string]any{"sampler_config": map[string]any{"temperature": 0.7}}
	if !reflect.DeepEqual(req["model_config_blocks"], wantBlocks) {
		t.Fatalf("blocks: %#v", req["model_config_blocks"])
	}
	if _, has := req["sampler_config"]; has {
		t.Fatal("block leaked into load fields")
	}
	flat, _ := c.LoadRequest("alpha", blocks)
	if _, has := flat["model_config_blocks"]; has {
		t.Fatal("flat entry should carry no blocks")
	}
}

const commented = `# OpenArc config
server:
  host: localhost # bind address
  port: 8000

startup_models: ${OPENARC_AUTOLOAD_MODELS:-}

models:
  # keep me
  existing:
    load_config:
      model_path: /m
`

func TestSetModelPreservesCommentsAndEnvRefs(t *testing.T) {
	path := write(t, commented)
	c := load(t, path)
	err := c.SetModel("new", OrderedMap{
		{"load_config", OrderedMap{{"model_name", "new"}, {"model_path", "/n"}, {"model_type", "llm"}}},
		{"runtime_config", map[string]any{"B": 1, "A": "x"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	raw, _ := os.ReadFile(path)
	text := string(raw)
	for _, want := range []string{"# OpenArc config", "# bind address", "# keep me", "${OPENARC_AUTOLOAD_MODELS:-}"} {
		if !strings.Contains(text, want) {
			t.Errorf("lost %q:\n%s", want, text)
		}
	}
	if strings.Index(text, "model_name: new") > strings.Index(text, "model_type: llm") {
		t.Error("load_config key order not kept")
	}
	if strings.Index(text, "A: x") > strings.Index(text, "B: 1") {
		t.Error("plain maps should be written with sorted keys")
	}
	if got := c.ModelNames(); !reflect.DeepEqual(got, []string{"existing", "new"}) {
		t.Fatalf("names after add: %v", got)
	}

	// Replacing keeps the entry's position.
	if err := c.SetModel("existing", OrderedMap{{"load_config", OrderedMap{{"model_path", "/m2"}}}}); err != nil {
		t.Fatal(err)
	}
	if got := c.ModelNames(); !reflect.DeepEqual(got, []string{"existing", "new"}) {
		t.Fatalf("names after replace: %v", got)
	}
	cfg, _ := c.ModelConfig("existing", nil)
	if cfg["model_path"] != "/m2" {
		t.Fatalf("replace: %#v", cfg)
	}
}

func TestSetModelCreatesFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.yaml")
	c := load(t, path)
	if err := c.SetModel("m", OrderedMap{{"load_config", OrderedMap{{"device", "CPU"}}}}); err != nil {
		t.Fatal(err)
	}
	reloaded := load(t, path)
	cfg, ok := reloaded.ModelConfig("m", nil)
	if !ok || cfg["device"] != "CPU" {
		t.Fatalf("got %#v", cfg)
	}
}

func TestRemoveModel(t *testing.T) {
	path := write(t, commented)
	c := load(t, path)
	if ok, err := c.RemoveModel("nope"); ok || err != nil {
		t.Fatal("removing an unknown model should be a no-op")
	}
	ok, err := c.RemoveModel("existing")
	if !ok || err != nil {
		t.Fatal(ok, err)
	}
	if len(load(t, path).ModelNames()) != 0 {
		t.Fatal("model not removed")
	}
	raw, _ := os.ReadFile(path)
	if !strings.Contains(string(raw), "# bind address") {
		t.Fatal("comments lost on remove")
	}
}

func TestSaveSkipsUnchangedContent(t *testing.T) {
	path := write(t, "models:\n  m:\n    load_config:\n      device: CPU\n")
	if err := os.Chmod(path, 0o444); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.Chmod(path, 0o644) })
	if os.Geteuid() == 0 {
		t.Skip("root ignores file permissions")
	}
	c := load(t, path)
	if err := c.SetModel("m", OrderedMap{{"load_config", OrderedMap{{"device", "CPU"}}}}); err != nil {
		t.Fatalf("unchanged write to a read-only file should be skipped: %v", err)
	}
}
