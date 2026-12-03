// Package project locates the OpenArc checkout the CLI operates on.
//
// The Go binary can live anywhere on PATH, but config.yaml, the benchmark
// database and the Python server live in the OpenArc project root. The root is
// found, in order, from:
//
//  1. $OPENARC_HOME
//  2. the current directory or any parent
//  3. the directory holding the openarc binary, or any parent
//
// A directory counts as the root when it holds pyproject.toml declaring the
// OpenArc project and a src/server package.
package project

import (
	"bufio"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
)

// ErrNotFound is returned when no OpenArc checkout can be located.
var ErrNotFound = errors.New(
	"cannot locate the OpenArc project: run openarc inside the checkout, or set OPENARC_HOME",
)

// Root returns the OpenArc project root.
func Root() (string, error) {
	if home := os.Getenv("OPENARC_HOME"); home != "" {
		abs, err := filepath.Abs(home)
		if err != nil {
			return "", err
		}
		if !IsRoot(abs) {
			return "", fmt.Errorf("OPENARC_HOME=%s is not an OpenArc checkout (no pyproject.toml for OpenArc with src/server)", home)
		}
		return abs, nil
	}
	if cwd, err := os.Getwd(); err == nil {
		if root, ok := searchUp(cwd); ok {
			return root, nil
		}
	}
	if exe, err := os.Executable(); err == nil {
		if resolved, err := filepath.EvalSymlinks(exe); err == nil {
			exe = resolved
		}
		if root, ok := searchUp(filepath.Dir(exe)); ok {
			return root, nil
		}
	}
	return "", ErrNotFound
}

func searchUp(dir string) (string, bool) {
	for {
		if IsRoot(dir) {
			return dir, true
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return "", false
		}
		dir = parent
	}
}

// IsRoot reports whether dir is an OpenArc checkout.
func IsRoot(dir string) bool {
	if st, err := os.Stat(filepath.Join(dir, "src", "server")); err != nil || !st.IsDir() {
		return false
	}
	f, err := os.Open(filepath.Join(dir, "pyproject.toml"))
	if err != nil {
		return false
	}
	defer f.Close()
	scanner := bufio.NewScanner(f)
	for scanner.Scan() {
		line := strings.ReplaceAll(scanner.Text(), " ", "")
		if strings.EqualFold(line, `name="OpenArc"`) {
			return true
		}
	}
	return false
}

// ConfigFile returns $OPENARC_CONFIG_FILE when set, otherwise config.yaml in
// the project root. The result is absolute so relative model paths can be
// resolved against its directory.
func ConfigFile() (string, error) {
	if env := os.Getenv("OPENARC_CONFIG_FILE"); env != "" {
		return filepath.Abs(env)
	}
	root, err := Root()
	if err != nil {
		return "", fmt.Errorf("%w (or set OPENARC_CONFIG_FILE)", err)
	}
	return filepath.Join(root, "config.yaml"), nil
}

// BenchDB returns $OPENARC_BENCH_DB when set, otherwise openarc_bench.db in
// the project root.
func BenchDB() (string, error) {
	if env := os.Getenv("OPENARC_BENCH_DB"); env != "" {
		return filepath.Abs(env)
	}
	root, err := Root()
	if err != nil {
		return "", fmt.Errorf("%w (or set OPENARC_BENCH_DB)", err)
	}
	return filepath.Join(root, "openarc_bench.db"), nil
}

// Python returns the interpreter that runs the server: $OPENARC_PYTHON, else
// the project's uv virtualenv, else python3/python from PATH.
func Python(root string) (string, error) {
	if env := os.Getenv("OPENARC_PYTHON"); env != "" {
		return env, nil
	}
	venv := filepath.Join(root, ".venv", "bin", "python")
	if runtime.GOOS == "windows" {
		venv = filepath.Join(root, ".venv", "Scripts", "python.exe")
	}
	if _, err := os.Stat(venv); err == nil {
		return venv, nil
	}
	for _, name := range []string{"python3", "python"} {
		if path, err := exec.LookPath(name); err == nil {
			return path, nil
		}
	}
	return "", fmt.Errorf("no Python interpreter found: create %s with `uv sync`, or set OPENARC_PYTHON", venv)
}
