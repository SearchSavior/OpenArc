package modelfiles

import (
	"os"
	"path/filepath"
	"testing"
)

func touch(t *testing.T, path string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, nil, 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestHasOpenVINOModel(t *testing.T) {
	dir := t.TempDir()
	if HasOpenVINOModel(dir) {
		t.Fatal("empty dir reported as a model")
	}
	touch(t, filepath.Join(dir, "openvino_model.xml"))
	if HasOpenVINOModel(dir) {
		t.Fatal("xml alone reported as a model")
	}
	touch(t, filepath.Join(dir, "sub", "openvino_model.bin"))
	if !HasOpenVINOModel(dir) {
		t.Fatal("nested bin+xml not found")
	}
	if !HasOpenVINOModel(filepath.Join(dir, "openvino_model.xml")) {
		t.Fatal("a file path should search its parent")
	}
	if HasOpenVINOModel(filepath.Join(dir, "missing")) {
		t.Fatal("missing path reported as a model")
	}
}

func TestHasBinOrXML(t *testing.T) {
	dir := t.TempDir()
	if HasBinOrXML(dir) || HasBinOrXML("") {
		t.Fatal("empty reported as having weights")
	}
	touch(t, filepath.Join(dir, "a", "weights.BIN"))
	if !HasBinOrXML(dir) {
		t.Fatal("bin not found")
	}
}

func writeConfig(t *testing.T, dir, body string) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestResolveToolCallParser(t *testing.T) {
	for arch, want := range ToolCallTypes {
		dir := t.TempDir()
		writeConfig(t, dir, `{"architectures": ["`+arch+`"]}`)
		if got := ResolveToolCallParser(dir); got != want {
			t.Errorf("%s: got %q want %q", arch, got, want)
		}
	}

	dir := t.TempDir()
	writeConfig(t, dir, `{"architectures": "Qwen3_5ForConditionalGeneration"}`)
	if got := ResolveToolCallParser(dir); got != "qwen35" {
		t.Errorf("string architectures: got %q", got)
	}
	writeConfig(t, dir, `{"architectures": ["invalid"]}`)
	if got := ResolveToolCallParser(dir); got != "" {
		t.Errorf("unknown architecture: got %q", got)
	}
	writeConfig(t, dir, `not json`)
	if got := ResolveToolCallParser(dir); got != "" {
		t.Errorf("bad json: got %q", got)
	}
	if got := ResolveToolCallParser(filepath.Join(dir, "missing")); got != "" {
		t.Errorf("missing dir: got %q", got)
	}
}
