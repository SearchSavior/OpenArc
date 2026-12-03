package benchdb

import (
	"database/sql"
	"path/filepath"
	"testing"
)

func TestOpenMigratesAndSaves(t *testing.T) {
	path := filepath.Join(t.TempDir(), "bench.db")

	// A database from before depth/device/runtime_config/prefix-cache columns.
	old, err := sql.Open("sqlite", path)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := old.Exec(`CREATE TABLE benchmark_results (
        bench_id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, timestamp TEXT NOT NULL,
        model_name TEXT NOT NULL, input_tokens INTEGER NOT NULL, max_tokens INTEGER NOT NULL,
        run_number INTEGER NOT NULL, ttft_s TEXT, tpot_ms TEXT, prefill_throughput_tokens_s TEXT,
        decode_throughput_tokens_s TEXT, decode_duration_s TEXT, input_token_count TEXT,
        new_token_count TEXT, total_token_count TEXT)`); err != nil {
		t.Fatal(err)
	}
	old.Close()

	db, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	r := Result{Depth: 8, InputTokens: 16, MaxTokens: 32, Run: 1, TTFT: 0.25, PrefixCacheHitTokens: 4}
	if err := db.Save("m", "run", "CPU", `{"A":1}`, r); err != nil {
		t.Fatal(err)
	}
	var depth, hits int
	var ttft, device string
	row := db.db.QueryRow("SELECT depth_tokens, prefix_cache_hit_tokens, ttft_s, device FROM benchmark_results")
	if err := row.Scan(&depth, &hits, &ttft, &device); err != nil {
		t.Fatal(err)
	}
	if depth != 8 || hits != 4 || ttft != "0.25" || device != "CPU" {
		t.Fatal(depth, hits, ttft, device)
	}
}
