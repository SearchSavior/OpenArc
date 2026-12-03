package commands

import (
	"bytes"
	"context"
	"database/sql"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"

	"gopkg.in/yaml.v3"
	_ "modernc.org/sqlite"
)

// testEnv is a throwaway project: a config.yaml, a model directory and a
// fake OpenArc server.
type testEnv struct {
	t          *testing.T
	dir        string
	configPath string
	modelDir   string
	dbPath     string

	mu       sync.Mutex
	requests []recorded
	handlers map[string]http.HandlerFunc
	srv      *httptest.Server
}

type recorded struct {
	Method, Path string
	Body         map[string]any
}

func newEnv(t *testing.T) *testEnv {
	t.Helper()
	dir := t.TempDir()
	e := &testEnv{
		t:          t,
		dir:        dir,
		configPath: filepath.Join(dir, "config.yaml"),
		modelDir:   filepath.Join(dir, "models", "qwen"),
		dbPath:     filepath.Join(dir, "bench.db"),
		handlers:   map[string]http.HandlerFunc{},
	}
	if err := os.MkdirAll(e.modelDir, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"openvino_model.bin", "openvino_model.xml"} {
		os.WriteFile(filepath.Join(e.modelDir, name), nil, 0o644)
	}
	os.WriteFile(filepath.Join(e.modelDir, "config.json"),
		[]byte(`{"architectures": ["Qwen3_5ForConditionalGeneration"]}`), 0o644)

	e.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		json.NewDecoder(r.Body).Decode(&body)
		e.mu.Lock()
		e.requests = append(e.requests, recorded{r.Method, r.URL.Path, body})
		h := e.handlers[r.Method+" "+r.URL.Path]
		e.mu.Unlock()
		if h == nil {
			http.NotFound(w, r)
			return
		}
		h(w, r)
	}))
	t.Cleanup(e.srv.Close)
	host, port, _ := net.SplitHostPort(strings.TrimPrefix(e.srv.URL, "http://"))
	e.writeConfig("server:\n  host: " + host + "\n  port: " + port + "\n")

	t.Setenv("OPENARC_CONFIG_FILE", e.configPath)
	t.Setenv("OPENARC_BENCH_DB", e.dbPath)
	t.Setenv("OPENARC_API_KEY", "")
	return e
}

func (e *testEnv) writeConfig(body string) {
	if err := os.WriteFile(e.configPath, []byte(body), 0o644); err != nil {
		e.t.Fatal(err)
	}
}

func (e *testEnv) appendConfig(body string) {
	raw, _ := os.ReadFile(e.configPath)
	e.writeConfig(string(raw) + body)
}

func (e *testEnv) handle(route string, status int, body any) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.handlers[route] = func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		json.NewEncoder(w).Encode(body)
	}
}

func (e *testEnv) requestsTo(path string) []recorded {
	e.mu.Lock()
	defer e.mu.Unlock()
	var out []recorded
	for _, r := range e.requests {
		if r.Path == path {
			out = append(out, r)
		}
	}
	return out
}

func (e *testEnv) run(stdin string, args ...string) (int, string) {
	var out bytes.Buffer
	code := Run(context.Background(), args, strings.NewReader(stdin), &out, &out)
	return code, out.String()
}

func (e *testEnv) config() map[string]any {
	raw, err := os.ReadFile(e.configPath)
	if err != nil {
		e.t.Fatal(err)
	}
	var cfg map[string]any
	if err := yaml.Unmarshal(raw, &cfg); err != nil {
		e.t.Fatal(err)
	}
	return cfg
}

func (e *testEnv) model(name string) map[string]any {
	models, _ := e.config()["models"].(map[string]any)
	m, _ := models[name].(map[string]any)
	return m
}

func dig(m map[string]any, keys ...string) any {
	var cur any = m
	for _, k := range keys {
		mm, ok := cur.(map[string]any)
		if !ok {
			return nil
		}
		cur = mm[k]
	}
	return cur
}

func mustContain(t *testing.T, out string, wants ...string) {
	t.Helper()
	for _, w := range wants {
		if !strings.Contains(out, w) {
			t.Errorf("output missing %q:\n%s", w, out)
		}
	}
}

// ---- add ----

func TestAddWritesCanonicalEntry(t *testing.T) {
	e := newEnv(t)
	code, out := e.run("", "add", "--mn", "qwen", "--m", e.modelDir, "--en", "ovgenai", "--mt", "llm", "--d", "GPU",
		"--rtc", `{"PERFORMANCE_HINT": "LATENCY", "NUM_STREAMS": 2}`,
		"--temperature", "0.6", "--max-tokens", "256", "--max-num-seqs", "4",
		"--chat-template-kwargs", `{"enable_thinking": false}`, "--cw", "AUTO")
	if code != 0 {
		t.Fatalf("exit %d:\n%s", code, out)
	}
	mustContain(t, out, "Model configuration saved:", "openarc load qwen")

	m := e.model("qwen")
	load := m["load_config"].(map[string]any)
	if load["model_name"] != "qwen" || load["model_path"] != e.modelDir || load["device"] != "GPU" ||
		load["engine"] != "ovgenai" || load["model_type"] != "llm" {
		t.Fatalf("load_config: %#v", load)
	}
	if load["tool_call_parser"] != "qwen35" {
		t.Errorf("tool_call_parser not detected: %#v", load["tool_call_parser"])
	}
	if load["context_window"] != "auto" {
		t.Errorf("context_window: %#v", load["context_window"])
	}
	if dig(m, "runtime_config", "NUM_STREAMS") != 2 || dig(m, "runtime_config", "PERFORMANCE_HINT") != "LATENCY" {
		t.Errorf("runtime_config: %#v", m["runtime_config"])
	}
	if dig(m, "runtime_config", "CACHE_DIR") != filepath.Join(e.modelDir, "model_cache") {
		t.Errorf("CACHE_DIR default: %#v", m["runtime_config"])
	}
	if dig(m, "sampler_config", "temperature") != 0.6 || dig(m, "sampler_config", "max_tokens") != 256 {
		t.Errorf("sampler_config: %#v", m["sampler_config"])
	}
	if dig(m, "sampler_config", "chat_template_kwargs", "enable_thinking") != false {
		t.Errorf("json flag: %#v", m["sampler_config"])
	}
	if dig(m, "scheduler_config", "max_num_seqs") != 4 {
		t.Errorf("scheduler_config: %#v", m["scheduler_config"])
	}
	if _, has := m["kokoro_config"]; has {
		t.Error("unpassed blocks must not be written")
	}
}

func TestAddRoutesTTSFlagsAndKeepsExplicitCacheDir(t *testing.T) {
	e := newEnv(t)
	code, out := e.run("", "add", "--model-name", "tts", "--model-path", e.modelDir, "--engine", "openvino",
		"--model-type", "qwen3_tts_voice_clone", "--device", "CPU", "--temperature", "0.8",
		"--x-vector-only", "--ref-text", "hello", "--tool-call-parser", "hermes")
	if code != 0 {
		t.Fatalf("exit %d:\n%s", code, out)
	}
	m := e.model("tts")
	if dig(m, "qwen3_tts_config", "temperature") != 0.8 {
		t.Errorf("shared tts block: %#v", m)
	}
	if dig(m, "qwen3_tts_voice_clone_config", "x_vector_only") != true || dig(m, "qwen3_tts_voice_clone_config", "ref_text") != "hello" {
		t.Errorf("mode block: %#v", m)
	}
	if _, has := m["runtime_config"]; has {
		t.Error("non-llm models get no default CACHE_DIR")
	}
	if dig(m, "load_config", "tool_call_parser") != "hermes" {
		t.Error("explicit --tool-call-parser must win")
	}
}

func TestAddRejectsBadInput(t *testing.T) {
	e := newEnv(t)
	base := []string{"add", "--mn", "x", "--m", e.modelDir, "--en", "ovgenai", "--d", "CPU"}
	cases := []struct {
		name string
		args []string
		code int
		want string
	}{
		{"inapplicable flag", append(base, "--mt", "kokoro", "--temperature", "1"), 1, "do not apply to model_type 'kokoro'"},
		{"bad number", append(base, "--mt", "llm", "--temperature", "hot"), 1, "--temperature expects a number"},
		{"bad enum", append(base, "--mt", "kokoro", "--voice", "nobody"), 1, "--voice must be one of"},
		{"bad runtime config", append(base, "--mt", "llm", "--rtc", `[1]`), 1, "runtime_config must be a JSON object"},
		{"bad context window", append(base, "--mt", "llm", "--cw", "0"), 2, "must be a positive integer (tokens) or 'auto'"},
		{"bad model type", append(base, "--mt", "nope"), 2, `invalid value for --model-type: "nope"`},
		{"missing required", []string{"add", "--mn", "x"}, 2, "required flag(s)"},
		{"no model files", []string{"add", "--mn", "x", "--m", t.TempDir(), "--en", "ovgenai", "--mt", "llm", "--d", "CPU"}, 1, "Model file check failed!"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			code, out := e.run("", c.args...)
			if code != c.code {
				t.Fatalf("exit %d, want %d:\n%s", code, c.code, out)
			}
			mustContain(t, out, c.want)
		})
	}
	if e.model("x") != nil {
		t.Fatal("rejected add must not write the config")
	}
}

func TestAddResolvesRelativeModelPathAgainstConfig(t *testing.T) {
	e := newEnv(t)
	t.Chdir(t.TempDir()) // the relative path must not depend on the cwd
	code, out := e.run("", "add", "--mn", "rel", "--m", "models/qwen", "--en", "ovgenai", "--mt", "vlm", "--d", "CPU")
	if code != 0 {
		t.Fatalf("exit %d:\n%s", code, out)
	}
	m := e.model("rel")
	if dig(m, "load_config", "model_path") != "models/qwen" {
		t.Error("model_path should be stored as given")
	}
	if dig(m, "runtime_config", "CACHE_DIR") != filepath.Join(e.modelDir, "model_cache") {
		t.Errorf("CACHE_DIR: %#v", m["runtime_config"])
	}
}

// ---- list ----

func (e *testEnv) addModels() {
	e.appendConfig(`models:
  good:
    load_config:
      model_path: models/qwen
      model_type: llm
      engine: ovgenai
      device: GPU.0
    runtime_config:
      PERFORMANCE_HINT: LATENCY
    sampler_config:
      temperature: 0.5
  stale:
    load_config:
      model_path: /does/not/exist
      model_type: llm
      engine: ovgenai
      device: CPU
`)
}

func TestList(t *testing.T) {
	e := newEnv(t)
	code, out := e.run("", "list")
	if code != 0 {
		t.Fatal(out)
	}
	mustContain(t, out, "No model configurations found.")

	e.addModels()
	_, out = e.run("", "list")
	mustContain(t, out, "Saved Model Configurations (2):", "good", "stale")

	code, out = e.run("", "list", "good", "--v")
	if code != 0 {
		t.Fatal(out)
	}
	mustContain(t, out, "model_path", e.modelDir, "GPU.0", "PERFORMANCE_HINT", "LATENCY")

	if code, out = e.run("", "list", "nope", "--v"); code != 1 {
		t.Fatal(code, out)
	}
	mustContain(t, out, "Model not found:")
}

func TestListRemove(t *testing.T) {
	e := newEnv(t)
	e.addModels()
	if code, out := e.run("", "list", "--rm"); code != 1 || !strings.Contains(out, "model_name is required") {
		t.Fatal(code, out)
	}
	if code, out := e.run("", "list", "nope", "--rm"); code != 1 || !strings.Contains(out, "not found") {
		t.Fatal(code, out)
	}
	code, out := e.run("", "list", "good", "--remove")
	if code != 0 {
		t.Fatal(out)
	}
	mustContain(t, out, "Model configuration removed:")
	if e.model("good") != nil || e.model("stale") == nil {
		t.Fatal("wrong model removed")
	}
}

func TestListPrune(t *testing.T) {
	e := newEnv(t)
	e.addModels()

	code, out := e.run("n\n", "list", "prune")
	if code != 0 {
		t.Fatal(out)
	}
	mustContain(t, out, "Found 1 stale model configuration(s):", "stale", "Prune cancelled.")
	if e.model("stale") == nil {
		t.Fatal("cancelled prune removed a model")
	}

	_, out = e.run("y\n", "list", "prune")
	mustContain(t, out, "Removed 1/1 entries.")
	if e.model("stale") != nil || e.model("good") == nil {
		t.Fatal("prune removed the wrong models")
	}

	_, out = e.run("", "list", "prune")
	mustContain(t, out, "No stale model configurations found.")
}

// ---- load / unload / status ----

func TestLoadSendsConfigAndRelaysWarning(t *testing.T) {
	e := newEnv(t)
	e.addModels()
	e.handle("POST /openarc/load", 200, map[string]any{"status": "loaded", "warning": "!!! context too big !!!"})

	code, out := e.run("", "load", "good")
	if code != 0 {
		t.Fatalf("exit %d:\n%s", code, out)
	}
	mustContain(t, out, "good loaded!", "!!! context too big !!!", "All models loaded! (1/1)")

	reqs := e.requestsTo("/openarc/load")
	if len(reqs) != 1 {
		t.Fatal(reqs)
	}
	body := reqs[0].Body
	if body["model_name"] != "good" || body["model_path"] != e.modelDir || body["device"] != "GPU.0" {
		t.Errorf("load body: %#v", body)
	}
	if dig(body, "runtime_config", "PERFORMANCE_HINT") != "LATENCY" {
		t.Errorf("runtime_config: %#v", body)
	}
	if dig(body, "model_config_blocks", "sampler_config", "temperature") != 0.5 {
		t.Errorf("model_config_blocks: %#v", body)
	}
}

func TestLoadPartialFailure(t *testing.T) {
	e := newEnv(t)
	e.addModels()
	e.handle("POST /openarc/load", 200, map[string]any{"status": "loaded"})
	code, out := e.run("", "load", "good", "stale", "missing")
	if code != 1 {
		t.Fatalf("exit %d:\n%s", code, out)
	}
	mustContain(t, out, "Starting load queue... (3 models)", "(2/3)", "Model file check failed!",
		"Model configuration not found:", "Partial success: 1/3 models loaded", "✗ Failed: stale, missing")
}

func TestUnload(t *testing.T) {
	e := newEnv(t)
	e.handle("POST /openarc/unload", 404, map[string]any{"detail": "Model 'b' not found"})
	code, out := e.run("", "unload", "b")
	if code != 1 {
		t.Fatal(out)
	}
	mustContain(t, out, "error: 404", "Model 'b' not found", "All models failed to unload! (0/1)")

	e.handle("POST /openarc/unload", 200, map[string]any{"model_name": "b", "status": "unloading"})
	code, out = e.run("", "unload", "b")
	if code != 0 {
		t.Fatal(out)
	}
	mustContain(t, out, "Model 'b' unloaded successfully", "All models unloaded! (1/1)")
	if got := e.requestsTo("/openarc/unload")[1].Body["model_name"]; got != "b" {
		t.Fatal(got)
	}
}

func TestStatus(t *testing.T) {
	e := newEnv(t)
	e.handle("GET /openarc/status", 200, map[string]any{"models": []any{}, "total_loaded_models": 0})
	_, out := e.run("", "status")
	mustContain(t, out, "No models currently loaded.")

	e.handle("GET /openarc/status", 200, map[string]any{
		"total_loaded_models": 1,
		"models": []map[string]any{{
			"model_name": "qwen", "device": "GPU", "model_type": "llm", "engine": "ovgenai",
			"status": "loaded", "time_loaded": "2026-12-03T10:00:00",
		}},
	})
	code, out := e.run("", "status")
	if code != 0 {
		t.Fatal(out)
	}
	mustContain(t, out, "Loaded Models (1)", "qwen", "ovgenai", "Total models loaded: 1")
}

func TestServerDownIsReported(t *testing.T) {
	e := newEnv(t)
	e.srv.Close()
	code, out := e.run("", "status")
	if code != 1 {
		t.Fatal(code, out)
	}
	mustContain(t, out, "Request failed:", "openarc serve start")
}

func TestAPIKeyIsSent(t *testing.T) {
	e := newEnv(t)
	t.Setenv("OPENARC_API_KEY", "secret")
	var auth string
	e.handlers["GET /openarc/status"] = func(w http.ResponseWriter, r *http.Request) {
		auth = r.Header.Get("Authorization")
		w.Write([]byte(`{"models": [], "total_loaded_models": 0}`))
	}
	e.run("", "status")
	if auth != "Bearer secret" {
		t.Fatal(auth)
	}
}

// ---- bench ----

func TestBench(t *testing.T) {
	e := newEnv(t)
	e.handle("GET /openarc/status", 200, map[string]any{"models": []map[string]any{{
		"model_name": "qwen", "device": "HETERO:GPU.0,CPU", "model_type": "llm",
		"runtime_config": map[string]any{"CACHE_DIR": "/very/private/path/model_cache", "NUM_STREAMS": 1},
	}}})
	e.handle("GET /openarc/devices", 200, map[string]any{"devices": []map[string]string{
		{"id": "CPU", "full_name": "Fake CPU"}, {"id": "GPU.0", "full_name": "Fake GPU"},
	}})
	e.handle("POST /openarc/bench", 200, map[string]any{"metrics": map[string]any{
		"ttft (s)": 0.125, "tpot (ms)": 10.0, "prefill_throughput (tokens/s)": 1000.0,
		"decode_throughput (tokens/s)": 100.0, "decode_duration (s)": 1.28,
		"input_token": 16, "new_token": 128, "total_token": 144, "prefix_cache_hit_tokens": 8,
	}})

	code, out := e.run("", "bench", "qwen", "-p", "16,32", "--p", "64", "--n", "8", "-r", "2", "-d", "4", "--temp", "0.3")
	if code != 0 {
		t.Fatalf("exit %d:\n%s", code, out)
	}
	mustContain(t, out, "input tokens: [16 32 64]", "HETERO configuration detected: Fake GPU, Fake CPU",
		`runtime_config: {"CACHE_DIR": "model_cache", "NUM_STREAMS": 1}`, "Total: 6 runs", "0.12", "1000.0")

	reqs := e.requestsTo("/openarc/bench")
	if len(reqs) != 6 {
		t.Fatalf("%d bench requests", len(reqs))
	}
	first := reqs[0].Body
	if first["model"] != "qwen" || first["input_tokens"] != 16.0 || first["depth"] != 4.0 ||
		first["max_tokens"] != 8.0 || first["temperature"] != 0.3 {
		t.Errorf("payload: %#v", first)
	}
	if _, has := first["top_k"]; has {
		t.Error("unset sampling options must not be sent")
	}

	db, err := sql.Open("sqlite", e.dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	var rows int
	var device, rc string
	db.QueryRow("SELECT COUNT(*), MAX(device), MAX(runtime_config) FROM benchmark_results").Scan(&rows, &device, &rc)
	if rows != 6 || device != "HETERO: Fake GPU, Fake CPU" || !strings.Contains(rc, `"model_cache"`) {
		t.Fatal(rows, device, rc)
	}
}

func TestBenchModelNotLoaded(t *testing.T) {
	e := newEnv(t)
	e.handle("GET /openarc/status", 200, map[string]any{"models": []map[string]any{{"model_name": "other"}}})
	code, out := e.run("", "bench", "qwen")
	if code != 1 {
		t.Fatal(out)
	}
	mustContain(t, out, "'qwen' not found in loaded models", "Available models: other")
}

func TestBenchAllRunsFail(t *testing.T) {
	e := newEnv(t)
	e.handle("GET /openarc/status", 200, map[string]any{"models": []map[string]any{{"model_name": "qwen", "device": "CPU"}}})
	e.handle("POST /openarc/bench", 400, map[string]any{"detail": "nope"})
	code, out := e.run("", "bench", "qwen", "-r", "1")
	if code != 1 {
		t.Fatal(out)
	}
	mustContain(t, out, "Benchmark request failed: 400", "nope", "No benchmark results collected!")
}

// ---- tool ----

func TestToolDeviceCommands(t *testing.T) {
	e := newEnv(t)
	e.handle("GET /openarc/devices", 200, map[string]any{"devices": []map[string]string{{"id": "GPU.0", "full_name": "Fake GPU"}}})
	code, out := e.run("", "tool", "device-detect")
	if code != 0 {
		t.Fatal(out)
	}
	mustContain(t, out, "GPU.0", "Fake GPU", "Sanity test passed: found 1 device(s)")

	e.handlers["GET /openarc/devices/properties"] = func(w http.ResponseWriter, _ *http.Request) {
		w.Write([]byte(`{"devices": {"GPU.0": {"ZED": "last-alphabetically", "ALPHA": "1"}}}`))
	}
	code, out = e.run("", "tool", "device-props")
	if code != 0 {
		t.Fatal(out)
	}
	mustContain(t, out, "Device: GPU.0", "Found 1 device(s)")
	if strings.Index(out, "ZED") > strings.Index(out, "ALPHA") {
		t.Error("device properties must keep the server's order")
	}

	e.handle("GET /openarc/devices", 200, map[string]any{"devices": []any{}})
	if code, _ := e.run("", "tool", "device-detect"); code != 1 {
		t.Fatal("no devices should fail the sanity test")
	}
}

func TestToolInspectIR(t *testing.T) {
	e := newEnv(t)
	e.addModels()
	e.handle("POST /openarc/inspect-ir", 200, map[string]any{
		"openvino_version": "2026.3",
		"files":            []string{"openvino_model.xml"},
		"models": []map[string]any{{
			"file": "openvino_model.xml", "friendly_name": "Model0", "size_bytes": 2 * 1024 * 1024,
			"total_ops": 3, "ops": []map[string]any{{"opset": "1", "type": "MatMul", "count": 3}},
			"targets": []map[string]any{{"target": "MatMul", "count": 3, "found": true}},
		}},
		"aggregate_targets": []map[string]any{{"target": "MatMul", "count": 3, "found": true}},
	})

	code, out := e.run("", "tool", "inspect-ir", "good", "-s", "MatMul")
	if code != 0 {
		t.Fatal(out)
	}
	mustContain(t, out, "OpenVINO version: 2026.3", "IR: openvino_model.xml", "2.00 MB", "MatMul", "FOUND",
		"Aggregate Target Summary")
	body := e.requestsTo("/openarc/inspect-ir")[0].Body
	if body["path"] != e.modelDir || dig(body, "search_targets") == nil {
		t.Fatalf("by name: %#v", body)
	}

	t.Chdir(e.dir)
	e.run("", "tool", "inspect-ir", "models/qwen")
	if got := e.requestsTo("/openarc/inspect-ir")[1].Body["path"]; got != e.modelDir {
		t.Fatalf("by path: %#v", got)
	}

	e.handle("POST /openarc/inspect-ir", 400, map[string]any{"detail": "Path does not exist: /x"})
	code, out = e.run("", "tool", "inspect-ir", "/x")
	if code != 1 {
		t.Fatal(out)
	}
	mustContain(t, out, "Path does not exist: /x", "openarc list")
}

// ---- serve ----

func TestServeStartExecsLauncher(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("fake interpreter is a shell script")
	}
	e := newEnv(t)
	e.addModels()

	root := filepath.Join(e.dir, "openarc")
	os.MkdirAll(filepath.Join(root, "src", "server"), 0o755)
	os.WriteFile(filepath.Join(root, "pyproject.toml"), []byte("[project]\nname = \"OpenArc\"\n"), 0o644)
	record := filepath.Join(e.dir, "record.txt")
	python := filepath.Join(e.dir, "python")
	os.WriteFile(python, []byte(`#!/bin/sh
{ pwd; echo "$@"; echo "$OPENARC_STARTUP_MODELS"; echo "$OPENARC_API_KEY_REQUIRED"; } > "`+record+`"
exit 3
`), 0o755)
	t.Setenv("OPENARC_HOME", root)
	t.Setenv("OPENARC_PYTHON", python)

	code, out := e.run("", "serve", "start", "--port", "9001", "--lm", "good", "missing", "-vv")
	if code != 3 {
		t.Fatalf("exit %d should be the server's:\n%s", code, out)
	}
	mustContain(t, out, "Models not in config (will be skipped):", "missing", "Models to load on startup: good, missing",
		"OPENARC_API_KEY_REQUIRED=False", "Starting OpenArc server on 0.0.0.0:9001")

	raw, _ := os.ReadFile(record)
	lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
	wantDir, _ := filepath.EvalSymlinks(root)
	gotDir, _ := filepath.EvalSymlinks(lines[0])
	if gotDir != wantDir || lines[1] != "-m src.server.launch --host 0.0.0.0 --port 9001 -vv" ||
		lines[2] != "good,missing" || lines[3] != "false" {
		t.Fatalf("launcher saw: %q", lines)
	}

	t.Setenv("OPENARC_API_KEY", "")
	code, out = e.run("", "serve", "start", "--use-api-key")
	if code != 1 {
		t.Fatal(out)
	}
	mustContain(t, out, "OPENARC_API_KEY has not been set")
}

// ---- help ----

func TestHelpLinksRuntimeConfigDocs(t *testing.T) {
	e := newEnv(t)
	code, out := e.run("", "add", "--help")
	if code != 0 {
		t.Fatal(out)
	}
	flat := strings.Join(strings.Fields(strings.ReplaceAll(out, "│", "")), "")
	mustContain(t, flat, "https://searchsavior.github.io/OpenArc/configure/#runtime_config")
	mustContain(t, out, "--runtime-config", "sampler_config", "scheduler_config", "--max-num-seqs", "--voice")
}

func TestUsageErrorsExitTwo(t *testing.T) {
	e := newEnv(t)
	code, out := e.run("", "nope")
	if code != 2 {
		t.Fatal(code, out)
	}
	code, out = e.run("", "load")
	if code != 2 {
		t.Fatal(code, out)
	}
	mustContain(t, out, "Try 'openarc load --help' for help.")
}

func TestUnreadableConfigIsSetupError(t *testing.T) {
	e := newEnv(t)
	e.writeConfig("models: [unclosed")
	code, out := e.run("", "list")
	if code != 1 {
		t.Fatal(code, out)
	}
	mustContain(t, out, "failed to parse")
	if strings.Contains(out, "--help") {
		t.Error("setup errors should not suggest --help")
	}
}
