package commands

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/spf13/cobra"

	"github.com/SearchSavior/OpenArc/cli/internal/client"
	"github.com/SearchSavior/OpenArc/cli/internal/contracts"
	"github.com/SearchSavior/OpenArc/cli/internal/ui"
)

func newToolCmd(a *app) *cobra.Command {
	tool := &cobra.Command{
		Use:   "tool",
		Short: "Utility scripts (run on the server).",
		Long: `Utility scripts.

These query OpenVINO through the running server, so start it first with
'openarc serve start'.`,
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			return cmd.Help()
		},
	}
	tool.AddCommand(newDevicePropsCmd(a), newDeviceDetectCmd(a), newInspectIRCmd(a))
	return tool
}

func newDevicePropsCmd(a *app) *cobra.Command {
	return &cobra.Command{
		Use:   "device-props",
		Short: "Query OpenVINO device properties for all available devices.",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			c, err := a.client()
			if err != nil {
				return err
			}
			a.println(ui.Blue.Render("Querying device data for all devices..."))
			resp, err := c.Get(cmd.Context(), "/openarc/devices/properties")
			if err != nil {
				a.requestFailed(err)
				return exit(1)
			}
			if !resp.OK() {
				a.println(ui.Red.Render("Error querying device data: "), detail(resp))
				return exit(1)
			}
			var body struct {
				Devices json.RawMessage `json:"devices"`
			}
			if err := resp.JSON(&body); err != nil {
				a.println(ui.Red.Render(err.Error()))
				return exit(1)
			}
			devices, err := client.OrderedObject(body.Devices)
			if err != nil {
				a.println(ui.Red.Render("Error querying device data: "), err.Error())
				return exit(1)
			}

			a.println("\n", ui.Green.Render(fmt.Sprintf("Available Devices (%d):", len(devices))))
			if len(devices) == 0 {
				a.println(ui.Red.Render("No devices found!"))
				return exit(1)
			}
			width := ui.Width()
			for _, d := range devices {
				props, err := client.OrderedObject(d.Value)
				if err != nil {
					continue
				}
				lines := make([]string, len(props))
				for i, p := range props {
					var v string
					if json.Unmarshal(p.Value, &v) != nil {
						v = string(p.Value)
					}
					lines[i] = p.Key + ": " + v
				}
				a.println(ui.Panel("Device: "+d.Key, strings.Join(lines, "\n"), ui.Blue, width))
			}
			a.println("\n", ui.Green.Render(fmt.Sprintf("Found %d device(s)", len(devices))))
			return nil
		},
	}
}

type deviceInfo struct {
	ID       string `json:"id"`
	FullName string `json:"full_name"`
}

func newDeviceDetectCmd(a *app) *cobra.Command {
	return &cobra.Command{
		Use:   "device-detect",
		Short: "Detect available OpenVINO devices.",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			const failed = "Sanity test failed: No OpenVINO devices found! Maybe check your drivers?"
			c, err := a.client()
			if err != nil {
				return err
			}
			a.println(ui.Blue.Render("Detecting OpenVINO devices..."))
			resp, err := c.Get(cmd.Context(), "/openarc/devices")
			if err != nil {
				a.requestFailed(err)
				return exit(1)
			}
			var body struct {
				Devices []deviceInfo `json:"devices"`
			}
			if !resp.OK() || resp.JSON(&body) != nil {
				a.println(ui.Red.Render(failed), " ", detail(resp))
				return exit(1)
			}
			if len(body.Devices) == 0 {
				a.println(ui.Red.Render(failed))
				return exit(1)
			}
			rows := make([][]string, len(body.Devices))
			for i, d := range body.Devices {
				rows[i] = []string{fmt.Sprint(i + 1), d.ID, d.FullName}
			}
			a.println(ui.Table([]ui.Column{
				{Header: "Index", Style: ui.Cyan, Right: true},
				{Header: "Device", Style: ui.Green},
				{Header: "Full name", Style: ui.White},
			}, rows, ""))
			a.println("\n", ui.Green.Render(fmt.Sprintf("Sanity test passed: found %d device(s)", len(body.Devices))))
			return nil
		},
	}
}

// IR inspection response from POST /openarc/inspect-ir.
type irTarget struct {
	Target string `json:"target"`
	Count  int    `json:"count"`
	Found  bool   `json:"found"`
}

type irModel struct {
	File         string `json:"file"`
	FriendlyName string `json:"friendly_name"`
	SizeBytes    int64  `json:"size_bytes"`
	TotalOps     int    `json:"total_ops"`
	Ops          []struct {
		Opset string `json:"opset"`
		Type  string `json:"type"`
		Count int    `json:"count"`
	} `json:"ops"`
	Targets []irTarget `json:"targets"`
}

type irReport struct {
	OpenVINOVersion  string     `json:"openvino_version"`
	Files            []string   `json:"files"`
	Models           []irModel  `json:"models"`
	AggregateTargets []irTarget `json:"aggregate_targets"`
}

func newInspectIRCmd(a *app) *cobra.Command {
	cmd := &cobra.Command{
		Use:   "inspect-ir MODEL_REF",
		Short: "Inspect OpenVINO IR ops by model name or model path value.",
		Long: `Inspect OpenVINO IR ops by model name or model path value.

MODEL_REF is a model name from config.yaml, or a path to an IR .xml file or a
directory holding IR files. The server reads the path, so it must be visible
to the server.`,
		Args: cobra.ExactArgs(1),
	}
	cmd.Flags().StringP("search-targets", "s", "", "Comma delimited list of ops you want to check for.")
	cmd.RunE = func(cmd *cobra.Command, args []string) error {
		targets, _ := cmd.Flags().GetString("search-targets")
		return runInspectIR(a, cmd, args[0], targets)
	}
	return cmd
}

func runInspectIR(a *app, cmd *cobra.Command, ref, targets string) error {
	cfg, err := a.config()
	if err != nil {
		return err
	}
	path := ""
	if mc, ok := cfg.ModelConfig(ref, contracts.Get().BlockNames); ok {
		path, _ = mc["model_path"].(string)
		if path == "" {
			a.println(ui.Red.Render("No model_path found in configuration for:"), " ", ref)
			return exit(1)
		}
	} else {
		path = expandHome(ref)
		if abs, err := filepath.Abs(path); err == nil {
			path = abs
		}
	}

	var searchTargets []string
	if targets != "" {
		searchTargets = []string{targets}
	}
	c := client.New(cfg.BaseURL())
	resp, err := c.Post(cmd.Context(), "/openarc/inspect-ir", map[string]any{"path": path, "search_targets": searchTargets})
	if err != nil {
		a.requestFailed(err)
		return exit(1)
	}
	if !resp.OK() {
		a.println(ui.Red.Render("Error inspecting OpenVINO IR:"), " ", detail(resp))
		if resp.Status == 400 && !cfg.HasModel(ref) {
			a.println(ui.Yellow.Render("Tip: Use 'openarc list' to see saved configurations."))
		}
		return exit(1)
	}
	var report irReport
	if err := resp.JSON(&report); err != nil {
		a.println(ui.Red.Render(err.Error()))
		return exit(1)
	}
	renderIRReport(a, report, len(searchTargets) > 0)
	return nil
}

func expandHome(p string) string {
	if p == "~" || strings.HasPrefix(p, "~/") || strings.HasPrefix(p, `~\`) {
		if home, err := os.UserHomeDir(); err == nil {
			return filepath.Join(home, p[1:])
		}
	}
	return p
}

func formatBytes(n int64) string {
	mb := float64(n) / (1024 * 1024)
	if mb > 1000 {
		return fmt.Sprintf("%.2f GB", mb/1024)
	}
	return fmt.Sprintf("%.2f MB", mb)
}

func targetTable(targets []irTarget) string {
	rows := make([][]string, len(targets))
	for i, t := range targets {
		status := "MISSING"
		if t.Found {
			status = "FOUND"
		}
		rows[i] = []string{t.Target, fmt.Sprint(t.Count), status}
	}
	return ui.Table([]ui.Column{
		{Header: ui.Yellow.Render("Target"), Style: ui.White},
		{Header: ui.Yellow.Render("Count"), Style: ui.White, Right: true},
		{Header: ui.Yellow.Render("Status"), Style: ui.Cyan},
	}, rows, "")
}

func renderIRReport(a *app, r irReport, withTargets bool) {
	a.println(ui.Blue.Bold(true).Render("OpenVINO IR Ops"), " ", ui.Dim.Render("(model graph nodes)"))
	a.println(ui.White.Render("OpenVINO version:"), " ", ui.Cyan.Render(r.OpenVINOVersion))

	files := make([][]string, len(r.Files))
	for i, f := range r.Files {
		files[i] = []string{f}
	}
	a.println(ui.Table([]ui.Column{{Header: ui.Blue.Render("IR Files Found"), Style: ui.White}}, files, ""))

	for _, m := range r.Models {
		summary := ui.KeyValues([][2]string{
			{"Friendly name", ui.Cyan.Render(m.FriendlyName)},
			{"IR file size", ui.Yellow.Render(formatBytes(m.SizeBytes))},
			{"Total ops", ui.Green.Render(fmt.Sprint(m.TotalOps))},
		})
		a.println()
		a.println(ui.Panel("IR: "+m.File, summary, ui.Blue, 0))

		ops := make([][]string, len(m.Ops))
		for i, op := range m.Ops {
			ops[i] = []string{op.Opset, op.Type, fmt.Sprint(op.Count)}
		}
		a.println(ui.Table([]ui.Column{
			{Header: ui.Magenta.Render("Opset"), Style: ui.Cyan},
			{Header: ui.Magenta.Render("Op Type"), Style: ui.White},
			{Header: ui.Magenta.Render("Count"), Style: ui.White, Right: true},
		}, ops, ""))
		if withTargets {
			a.println(targetTable(m.Targets))
		}
	}
	if withTargets {
		a.println("\n", ui.Yellow.Bold(true).Render("Aggregate Target Summary (All Inspected IRs)"))
		a.println(targetTable(r.AggregateTargets))
	}
}
