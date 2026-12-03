package project

import (
	"os"
	"path/filepath"
	"testing"
)

func makeRoot(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	os.MkdirAll(filepath.Join(root, "src", "server"), 0o755)
	os.WriteFile(filepath.Join(root, "pyproject.toml"), []byte("[project]\nname = \"OpenArc\"\nversion = \"2\"\n"), 0o644)
	return root
}

func TestRootFromHomeAndCwd(t *testing.T) {
	root := makeRoot(t)
	t.Setenv("OPENARC_HOME", root)
	if got, err := Root(); err != nil || got != root {
		t.Fatal(got, err)
	}
	t.Setenv("OPENARC_HOME", t.TempDir())
	if _, err := Root(); err == nil {
		t.Fatal("a non-checkout OPENARC_HOME was accepted")
	}

	t.Setenv("OPENARC_HOME", "")
	nested := filepath.Join(root, "src", "server")
	t.Chdir(nested)
	got, err := Root()
	if err != nil {
		t.Fatal(err)
	}
	if want, _ := filepath.EvalSymlinks(root); mustEval(got) != want {
		t.Fatal(got, want)
	}
}

func mustEval(p string) string {
	r, _ := filepath.EvalSymlinks(p)
	return r
}

func TestIsRootNeedsOpenArcProject(t *testing.T) {
	root := makeRoot(t)
	if !IsRoot(root) {
		t.Fatal("root not recognised")
	}
	os.WriteFile(filepath.Join(root, "pyproject.toml"), []byte("[project]\nname = \"other\"\n"), 0o644)
	if IsRoot(root) {
		t.Fatal("another project accepted")
	}
}

func TestConfigFileAndBenchDB(t *testing.T) {
	root := makeRoot(t)
	t.Setenv("OPENARC_HOME", root)
	t.Setenv("OPENARC_CONFIG_FILE", "")
	t.Setenv("OPENARC_BENCH_DB", "")
	if got, _ := ConfigFile(); got != filepath.Join(root, "config.yaml") {
		t.Fatal(got)
	}
	if got, _ := BenchDB(); got != filepath.Join(root, "openarc_bench.db") {
		t.Fatal(got)
	}
	t.Setenv("OPENARC_CONFIG_FILE", "/etc/openarc.yaml")
	if got, _ := ConfigFile(); got != "/etc/openarc.yaml" {
		t.Fatal(got)
	}
}

func TestPythonPrefersEnvThenVenv(t *testing.T) {
	root := makeRoot(t)
	t.Setenv("OPENARC_PYTHON", "/custom/python")
	if got, _ := Python(root); got != "/custom/python" {
		t.Fatal(got)
	}
	t.Setenv("OPENARC_PYTHON", "")
	venv := filepath.Join(root, ".venv", "bin", "python")
	if os.PathSeparator == '\\' {
		venv = filepath.Join(root, ".venv", "Scripts", "python.exe")
	}
	os.MkdirAll(filepath.Dir(venv), 0o755)
	os.WriteFile(venv, nil, 0o755)
	if got, _ := Python(root); got != venv {
		t.Fatal(got)
	}
}
