// Package benchdb stores `openarc bench` results in SQLite.
package benchdb

import (
	"database/sql"
	"fmt"
	"strconv"
	"time"

	_ "modernc.org/sqlite"
)

const schema = `
CREATE TABLE IF NOT EXISTS benchmark_results (
    bench_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    model_name TEXT NOT NULL,
    device TEXT NOT NULL DEFAULT '',
    runtime_config TEXT NOT NULL DEFAULT '',
    depth_tokens INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL,
    max_tokens INTEGER NOT NULL,
    run_number INTEGER NOT NULL,
    ttft_s TEXT,
    tpot_ms TEXT,
    prefill_throughput_tokens_s TEXT,
    decode_throughput_tokens_s TEXT,
    decode_duration_s TEXT,
    input_token_count TEXT,
    new_token_count TEXT,
    total_token_count TEXT,
    prefix_cache_hit_tokens INTEGER NOT NULL DEFAULT 0
)`

// migrations add columns missing from databases created by older versions.
var migrations = []struct{ column, ddl string }{
	{"depth_tokens", "ALTER TABLE benchmark_results ADD COLUMN depth_tokens INTEGER NOT NULL DEFAULT 0"},
	{"device", "ALTER TABLE benchmark_results ADD COLUMN device TEXT NOT NULL DEFAULT ''"},
	{"runtime_config", "ALTER TABLE benchmark_results ADD COLUMN runtime_config TEXT NOT NULL DEFAULT ''"},
	{"prefix_cache_hit_tokens", "ALTER TABLE benchmark_results ADD COLUMN prefix_cache_hit_tokens INTEGER NOT NULL DEFAULT 0"},
}

// DB is an open benchmark database.
type DB struct{ db *sql.DB }

// Open opens (creating and migrating as needed) the database at path.
func Open(path string) (*DB, error) {
	db, err := sql.Open("sqlite", path)
	if err != nil {
		return nil, err
	}
	if _, err := db.Exec(schema); err != nil {
		db.Close()
		return nil, fmt.Errorf("init %s: %w", path, err)
	}
	cols, err := columns(db)
	if err != nil {
		db.Close()
		return nil, err
	}
	for _, m := range migrations {
		if !cols[m.column] {
			if _, err := db.Exec(m.ddl); err != nil {
				db.Close()
				return nil, fmt.Errorf("migrate %s: %w", path, err)
			}
		}
	}
	return &DB{db}, nil
}

func columns(db *sql.DB) (map[string]bool, error) {
	rows, err := db.Query("PRAGMA table_info(benchmark_results)")
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	cols := map[string]bool{}
	for rows.Next() {
		var (
			cid, notnull, pk int
			name, ctype      string
			dflt             sql.NullString
		)
		if err := rows.Scan(&cid, &name, &ctype, &notnull, &dflt, &pk); err != nil {
			return nil, err
		}
		cols[name] = true
	}
	return cols, rows.Err()
}

// Close closes the database.
func (d *DB) Close() error { return d.db.Close() }

// Result is one benchmark run.
type Result struct {
	Depth, InputTokens, MaxTokens, Run int
	TTFT, TPOT                         float64 // seconds, milliseconds
	PrefillThroughput                  float64 // tokens/s
	DecodeThroughput                   float64 // tokens/s
	DecodeDuration                     float64 // seconds
	InputTokenCount                    int64
	NewTokenCount                      int64
	TotalTokenCount                    int64
	PrefixCacheHitTokens               int64
}

func ftoa(f float64) string { return strconv.FormatFloat(f, 'f', -1, 64) }

// Save stores one result.
func (d *DB) Save(modelName, runID, device, runtimeConfig string, r Result) error {
	_, err := d.db.Exec(`
        INSERT INTO benchmark_results (
            run_id, timestamp, model_name, device, runtime_config, depth_tokens, input_tokens, max_tokens, run_number,
            ttft_s, tpot_ms, prefill_throughput_tokens_s, decode_throughput_tokens_s,
            decode_duration_s, input_token_count, new_token_count, total_token_count, prefix_cache_hit_tokens
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		runID, time.Now().Format("2006-01-02T15:04:05.000000"), modelName, device, runtimeConfig,
		r.Depth, r.InputTokens, r.MaxTokens, r.Run,
		ftoa(r.TTFT), ftoa(r.TPOT), ftoa(r.PrefillThroughput), ftoa(r.DecodeThroughput), ftoa(r.DecodeDuration),
		r.InputTokenCount, r.NewTokenCount, r.TotalTokenCount, r.PrefixCacheHitTokens,
	)
	return err
}
