package commands

import (
	"fmt"
	"strings"

	"github.com/spf13/cobra"

	"github.com/SearchSavior/OpenArc/cli/internal/contracts"
	"github.com/SearchSavior/OpenArc/cli/internal/modelfiles"
	"github.com/SearchSavior/OpenArc/cli/internal/ui"
)

func newLoadCmd(a *app) *cobra.Command {
	return &cobra.Command{
		Use:   "load MODEL_NAMES...",
		Short: "Load one or more models from saved configuration.",
		Long: `Load one or more models from saved configuration.

Examples:
  openarc load model_name
  openarc load Dolphin-X1 kokoro whisper`,
		Args: cobra.MinimumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error { return runLoad(a, cmd, args) },
	}
}

func newUnloadCmd(a *app) *cobra.Command {
	return &cobra.Command{
		Use:   "unload MODEL_NAMES...",
		Short: "Unload one or more models from registry and memory.",
		Long: `Unload one or more models from registry and memory.

Examples:
  openarc unload model1
  openarc unload Dolphin-X1 kokoro whisper`,
		Args: cobra.MinimumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error { return runUnload(a, cmd, args) },
	}
}

// queue runs one action per model and prints the load/unload summary.
type queue struct {
	a          *app
	verb, past string // "load", "loaded"
	ok, failed []string
}

func (q *queue) start(names []string) {
	if len(names) > 1 {
		q.a.println(ui.Blue.Render(fmt.Sprintf("Starting %s queue...", q.verb)), fmt.Sprintf(" (%d models)\n", len(names)))
	}
}

func (q *queue) announce(i, total int, name string) {
	if total > 1 {
		q.a.println(ui.Cyan.Render(fmt.Sprintf("(%d/%d)", i, total)), " ", ui.Blue.Render(q.verb+"ing"), " ", name)
	} else {
		q.a.println(ui.Blue.Render(q.verb+"ing"), " ", name)
	}
}

func (q *queue) finish(total int) error {
	a := q.a
	a.println(ui.Rule(60))
	switch {
	case len(q.failed) == 0:
		a.println(ui.Green.Render(fmt.Sprintf("All models %s!", q.past)), fmt.Sprintf(" (%d/%d)", len(q.ok), total))
	case len(q.ok) > 0:
		a.println(ui.Yellow.Render("Partial success:"), fmt.Sprintf(" %d/%d models %s", len(q.ok), total, q.past))
		a.println("   ", ui.Green.Render(fmt.Sprintf("✓ %s:", capitalize(q.past))), " ", strings.Join(q.ok, ", "))
		a.println("   ", ui.Red.Render("✗ Failed:"), " ", strings.Join(q.failed, ", "))
	default:
		a.println(ui.Red.Render(fmt.Sprintf("All models failed to %s!", q.verb)), fmt.Sprintf(" (0/%d)", total))
		a.println("   ", ui.Red.Render("✗ Failed:"), " ", strings.Join(q.failed, ", "))
	}
	a.println(ui.Dim.Render("Use 'openarc status' to see loaded models."))
	if len(q.failed) > 0 {
		return exit(1)
	}
	return nil
}

func capitalize(s string) string {
	if s == "" {
		return s
	}
	return strings.ToUpper(s[:1]) + s[1:]
}

func runLoad(a *app, cmd *cobra.Command, names []string) error {
	cfg, err := a.config()
	if err != nil {
		return err
	}
	c, err := a.client()
	if err != nil {
		return err
	}
	blockNames := contracts.Get().BlockNames

	q := &queue{a: a, verb: "load", past: "loaded"}
	q.start(names)
	for i, name := range names {
		q.announce(i+1, len(names), name)

		req, ok := cfg.LoadRequest(name, blockNames)
		if !ok {
			a.println(ui.Red.Render("Model configuration not found:"), " ", name)
			a.println(ui.Yellow.Render("Tip: Use 'openarc list' to see saved configurations."), "\n")
			q.failed = append(q.failed, name)
			continue
		}
		if path, _ := req["model_path"].(string); path != "" && !modelfiles.HasOpenVINOModel(path) {
			a.println(ui.Red.Render(fmt.Sprintf(modelCheckFailed, path)))
			q.failed = append(q.failed, name)
			continue
		}

		a.println(ui.Cyan.Render("...working"))
		resp, err := c.Post(cmd.Context(), "/openarc/load", req)
		if err != nil {
			a.requestFailed(err)
			a.println()
			q.failed = append(q.failed, name)
			continue
		}
		if !resp.OK() {
			a.println(ui.Red.Render(fmt.Sprintf("error: %d", resp.Status)))
			a.println(ui.Red.Render("Response:"), " ", detail(resp), "\n")
			q.failed = append(q.failed, name)
			continue
		}
		a.println(ui.Green.Render(name+" loaded!"), "\n")
		q.ok = append(q.ok, name)
		// The server relays a warning when context_window is pinned above the
		// model's real max_position_embeddings.
		var body struct {
			Warning string `json:"warning"`
		}
		if resp.JSON(&body) == nil && body.Warning != "" {
			a.println(ui.Red.Bold(true).Render(body.Warning), "\n")
		}
	}
	return q.finish(len(names))
}

func runUnload(a *app, cmd *cobra.Command, names []string) error {
	c, err := a.client()
	if err != nil {
		return err
	}
	q := &queue{a: a, verb: "unload", past: "unloaded"}
	q.start(names)
	for i, name := range names {
		q.announce(i+1, len(names), name)
		a.println(ui.Cyan.Render("...working"))
		resp, err := c.Post(cmd.Context(), "/openarc/unload", map[string]string{"model_name": name})
		if err != nil {
			a.requestFailed(err)
			a.println()
			q.failed = append(q.failed, name)
			continue
		}
		if !resp.OK() {
			a.println(ui.Red.Render(fmt.Sprintf("error: %d", resp.Status)))
			a.println(ui.Red.Render("Response:"), " ", detail(resp), "\n")
			q.failed = append(q.failed, name)
			continue
		}
		var body struct {
			Message string `json:"message"`
		}
		message := fmt.Sprintf("Model '%s' unloaded successfully", name)
		if resp.JSON(&body) == nil && body.Message != "" {
			message = body.Message
		}
		a.println(ui.Green.Render(message), "\n")
		q.ok = append(q.ok, name)
	}
	return q.finish(len(names))
}
