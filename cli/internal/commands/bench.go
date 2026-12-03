package commands

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/spf13/cobra"

	"github.com/SearchSavior/OpenArc/cli/internal/benchdb"
	"github.com/SearchSavior/OpenArc/cli/internal/client"
	"github.com/SearchSavior/OpenArc/cli/internal/project"
	"github.com/SearchSavior/OpenArc/cli/internal/ui"
)

func newBenchCmd(a *app) *cobra.Command {
	cmd := &cobra.Command{
		Use:   "bench MODEL_NAME",
		Short: "Benchmark inference with pseudo-random input tokens.",
		Long: `Benchmark inference with pseudo-random input tokens.

The server builds the input with the loaded model's tokenizer: LLMs get
random input_ids, VLMs a prompt calibrated to the same token count.
Results are saved to openarc_bench.db in the project root.

Examples:
  openarc bench Dolphin-X1
  openarc bench Dolphin-X1 -p 512 -n 128 -r 10
  openarc bench Dolphin-X1 -p 16,32,64 -n 128,256
  openarc bench Dolphin-X1 -p 16 -p 32 -n 128 -n 256
  openarc bench Dolphin-X1 -d 2048 -p 512 -n 128`,
		Args: cobra.ExactArgs(1),
	}
	f := cmd.Flags()
	f.IntSliceP("input-tokens", "p", []int{512}, "Number of prompt tokens. Comma-separated (-p 16,32) or repeated (-p 16 -p 32).")
	f.IntSliceP("max-tokens", "n", []int{128}, "Number of tokens to generate. Comma-separated or repeated.")
	f.IntP("runs", "r", 5, "Number of times to repeat each benchmark.")
	f.IntP("depth", "d", 0, "Random vocab tokens prepended as synthetic prior context before the p-token segment. Total prompt length is d+p.")
	f.Float64("temperature", 0, "Sampling temperature (server default: 1.0)")
	f.Int("top-k", 0, "Top-k sampling (server default: 50)")
	f.Float64("top-p", 0, "Top-p nucleus sampling (server default: 1.0)")
	f.Float64("repetition-penalty", 0, "Repetition penalty (server default: 1.0)")
	for _, name := range []string{"input-tokens", "max-tokens", "runs", "depth"} {
		showDefault(cmd, name)
	}
	aliases(cmd, map[string][]string{
		"input-tokens":       {"input_tokens", "p"},
		"max-tokens":         {"max_tokens", "n"},
		"runs":               {"r"},
		"temperature":        {"temp"},
		"top-k":              {"k"},
		"top-p":              {"p-nucleus"},
		"repetition-penalty": {"rep"},
	})
	cmd.RunE = func(cmd *cobra.Command, args []string) error { return runBench(a, cmd, args[0]) }
	return cmd
}

type benchMetrics map[string]any

func (m benchMetrics) float(key string) float64 {
	if v, ok := m[key].(float64); ok {
		return v
	}
	return 0
}

func (m benchMetrics) int(key string) int64 { return int64(m.float(key)) }

func runBench(a *app, cmd *cobra.Command, modelName string) error {
	f := cmd.Flags()
	pValues, _ := f.GetIntSlice("input-tokens")
	nValues, _ := f.GetIntSlice("max-tokens")
	runs, _ := f.GetInt("runs")
	depth, _ := f.GetInt("depth")
	if depth < 0 {
		a.println(ui.Red.Render("depth (-d) must be >= 0"))
		return exit(1)
	}
	if runs < 1 {
		a.println(ui.Red.Render("runs (-r) must be >= 1"))
		return exit(1)
	}
	for _, v := range append(append([]int{}, pValues...), nValues...) {
		if v < 1 {
			a.println(ui.Red.Render("input tokens (-p) and max tokens (-n) must be >= 1"))
			return exit(1)
		}
	}

	sampling := map[string]any{}
	if f.Changed("temperature") {
		sampling["temperature"], _ = f.GetFloat64("temperature")
	}
	if f.Changed("top-k") {
		sampling["top_k"], _ = f.GetInt("top-k")
	}
	if f.Changed("top-p") {
		sampling["top_p"], _ = f.GetFloat64("top-p")
	}
	if f.Changed("repetition-penalty") {
		sampling["repetition_penalty"], _ = f.GetFloat64("repetition-penalty")
	}

	c, err := a.client()
	if err != nil {
		return err
	}
	ctx := cmd.Context()

	a.println(ui.Cyan.Render("working..."), "\n")
	model, err := loadedModel(a, ctx, c, modelName)
	if err != nil || model == nil {
		return exit(1)
	}

	device, heteroNotice := deviceLabel(ctx, c, strings.TrimSpace(model.Device))
	runtimeConfig := runtimeConfigJSON(sanitizeRuntimeConfig(model.RuntimeConfig))

	dbPath, err := project.BenchDB()
	if err != nil {
		return setup(err)
	}
	db, err := benchdb.Open(dbPath)
	if err != nil {
		a.println(ui.Red.Render("Cannot open benchmark database: "), err.Error())
		return exit(1)
	}
	defer db.Close()

	a.println(fmt.Sprintf("depth: [%d]", depth))
	a.println(fmt.Sprintf("input tokens: %v", pValues))
	a.println(fmt.Sprintf("max tokens:   %v", nValues))
	a.println(fmt.Sprintf("runs: %d\n", runs))
	if heteroNotice != "" {
		a.println(heteroNotice, "\n")
	} else if device != "" {
		a.println("device: ", device, "\n")
	}
	if runtimeConfig != "" {
		a.println("runtime_config: ", runtimeConfig)
	}

	runID := newUUID()
	total := len(pValues) * len(nValues) * runs
	var results []benchdb.Result

	spin := ui.StartSpinner(a.out, a.out == os.Stdout && ui.IsTerminal(os.Stdout))
	count := 0
loop:
	for _, p := range pValues {
		for _, n := range nValues {
			for r := 1; r <= runs; r++ {
				if ctx.Err() != nil {
					break loop
				}
				count++
				spin.Set(ui.Dim.Render("benching...") +
					fmt.Sprintf(" (%d/%d) [d=%d, p=%d, n=%d, r=%d/%d]", count, total, depth, p, n, r, runs))

				payload := map[string]any{"model": modelName, "input_tokens": p, "depth": depth, "max_tokens": n}
				for k, v := range sampling {
					payload[k] = v
				}
				resp, err := c.Post(ctx, "/openarc/bench", payload)
				if err != nil {
					spin.Println(ui.Yellow.Render(fmt.Sprintf("Error in run %d: %v", r, err)))
					continue
				}
				if !resp.OK() {
					spin.Println(ui.Red.Render(fmt.Sprintf("Benchmark request failed: %d", resp.Status)))
					spin.Println(ui.Red.Render("Response: ") + detail(resp))
					continue
				}
				var body struct {
					Metrics benchMetrics `json:"metrics"`
				}
				if err := resp.JSON(&body); err != nil {
					spin.Println(ui.Yellow.Render(fmt.Sprintf("Error in run %d: %v", r, err)))
					continue
				}
				m := body.Metrics
				result := benchdb.Result{
					Depth: depth, InputTokens: p, MaxTokens: n, Run: r,
					TTFT:                 m.float("ttft (s)"),
					TPOT:                 m.float("tpot (ms)"),
					PrefillThroughput:    m.float("prefill_throughput (tokens/s)"),
					DecodeThroughput:     m.float("decode_throughput (tokens/s)"),
					DecodeDuration:       m.float("decode_duration (s)"),
					InputTokenCount:      m.int("input_token"),
					NewTokenCount:        m.int("new_token"),
					TotalTokenCount:      m.int("total_token"),
					PrefixCacheHitTokens: m.int("prefix_cache_hit_tokens"),
				}
				results = append(results, result)
				if err := db.Save(modelName, runID, device, runtimeConfig, result); err != nil {
					spin.Println(ui.Yellow.Render("Could not save result: " + err.Error()))
				}
			}
		}
	}
	spin.Stop()
	a.println()

	if len(results) == 0 {
		a.println(ui.Red.Render("No benchmark results collected!"))
		return exit(1)
	}

	a.println("\n", ui.Blue.Render(modelName), "\n")
	cols := []ui.Column{
		{Header: ui.Cyan.Render("run"), Right: true},
		{Header: ui.Cyan.Render("d"), Right: true},
		{Header: ui.Cyan.Render("p"), Right: true},
		{Header: ui.Cyan.Render("n"), Right: true},
		{Header: ui.Cyan.Render("ttft(s)"), Right: true},
		{Header: ui.Cyan.Render("tpot(ms)"), Right: true},
		{Header: ui.Cyan.Render("prefill(t/s)"), Right: true},
		{Header: ui.Cyan.Render("cache_hit"), Right: true},
		{Header: ui.Cyan.Render("decode(t/s)"), Right: true},
		{Header: ui.Cyan.Render("duration(s)"), Right: true},
	}
	rows := make([][]string, len(results))
	for i, r := range results {
		rows[i] = []string{
			fmt.Sprint(r.Run), fmt.Sprint(r.Depth), fmt.Sprint(r.InputTokens), fmt.Sprint(r.MaxTokens),
			fmt.Sprintf("%.2f", r.TTFT), fmt.Sprintf("%.2f", r.TPOT), fmt.Sprintf("%.1f", r.PrefillThroughput),
			fmt.Sprint(r.PrefixCacheHitTokens), fmt.Sprintf("%.1f", r.DecodeThroughput), fmt.Sprintf("%.2f", r.DecodeDuration),
		}
	}
	a.println(ui.Table(cols, rows, ""))
	a.println(ui.Dim.Render(fmt.Sprintf("Total: %d runs", len(results))))
	if ctx.Err() != nil {
		a.println(ui.Yellow.Render("Cancelled before all runs finished."))
		return exit(130)
	}
	return nil
}

// loadedModel finds modelName among the server's loaded models, printing why
// it cannot be benchmarked when it is not there.
func loadedModel(a *app, ctx context.Context, c *client.Client, modelName string) (*statusModel, error) {
	resp, err := c.Get(ctx, "/openarc/status")
	if err != nil {
		a.requestFailed(err)
		return nil, err
	}
	if !resp.OK() {
		a.println(ui.Red.Render(fmt.Sprintf("Failed to get model list: %d", resp.Status)))
		return nil, fmt.Errorf("status %d", resp.Status)
	}
	var status statusResponse
	if err := resp.JSON(&status); err != nil {
		a.println(ui.Red.Render(err.Error()))
		return nil, err
	}
	available := make([]string, 0, len(status.Models))
	for i, m := range status.Models {
		if m.ModelName == modelName {
			return &status.Models[i], nil
		}
		available = append(available, m.ModelName)
	}
	a.println(ui.Red.Render(fmt.Sprintf("'%s' not found in loaded models", modelName)))
	a.println(ui.Yellow.Render("Available models: " + strings.Join(available, ", ")))
	a.println(ui.Dim.Render("Use 'openarc status' to see loaded models."))
	return nil, nil
}

// deviceLabel turns a configured OpenVINO device string into the devices'
// FULL_DEVICE_NAMEs, as reported by the server. For HETERO it also returns a
// notice listing the backends.
func deviceLabel(ctx context.Context, c *client.Client, configured string) (string, string) {
	if configured == "" {
		return "", ""
	}
	names := map[string]string{}
	if resp, err := c.Get(ctx, "/openarc/devices"); err == nil && resp.OK() {
		var body struct {
			Devices []struct {
				ID       string `json:"id"`
				FullName string `json:"full_name"`
			} `json:"devices"`
		}
		if resp.JSON(&body) == nil {
			for _, d := range body.Devices {
				names[d.ID] = d.FullName
			}
		}
	}
	fullName := func(id string) string {
		if n := names[id]; n != "" {
			return n
		}
		return id
	}

	if prefix, backends, ok := strings.Cut(configured, ":"); ok && strings.EqualFold(prefix, "HETERO") {
		var resolved []string
		for _, d := range strings.Split(backends, ",") {
			if d = strings.TrimSpace(d); d != "" {
				resolved = append(resolved, fullName(d))
			}
		}
		if len(resolved) == 0 {
			return configured, ""
		}
		joined := strings.Join(resolved, ", ")
		return "HETERO: " + joined, "HETERO configuration detected: " + joined
	}
	return fullName(configured), ""
}

// sanitizeRuntimeConfig reduces path values of *_DIR properties to their last
// element, so results are comparable across machines.
func sanitizeRuntimeConfig(rc map[string]any) map[string]any {
	out := make(map[string]any, len(rc))
	for k, v := range rc {
		if s, ok := v.(string); ok && s != "" && strings.Contains(strings.ToUpper(k), "_DIR") {
			if base := filepath.Base(s); base != "." && base != string(filepath.Separator) {
				v = base
			}
		}
		out[k] = v
	}
	return out
}

// runtimeConfigJSON encodes rc with sorted keys and Python's json.dumps
// separators, the format earlier rows of openarc_bench.db were stored in.
func runtimeConfigJSON(rc map[string]any) string {
	if len(rc) == 0 {
		return ""
	}
	keys := make([]string, 0, len(rc))
	for k := range rc {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	parts := make([]string, len(keys))
	for i, k := range keys {
		key, _ := json.Marshal(k)
		val, err := json.Marshal(rc[k])
		if err != nil {
			val = []byte(`null`)
		}
		parts[i] = string(key) + ": " + string(val)
	}
	return "{" + strings.Join(parts, ", ") + "}"
}

// newUUID returns a random (version 4) UUID.
func newUUID() string {
	var b [16]byte
	_, _ = rand.Read(b[:])
	b[6] = b[6]&0x0f | 0x40
	b[8] = b[8]&0x3f | 0x80
	return fmt.Sprintf("%x-%x-%x-%x-%x", b[0:4], b[4:6], b[6:8], b[8:10], b[10:])
}
