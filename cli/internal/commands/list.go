package commands

import (
	"fmt"
	"sort"

	"github.com/spf13/cobra"

	"github.com/SearchSavior/OpenArc/cli/internal/contracts"
	"github.com/SearchSavior/OpenArc/cli/internal/modelfiles"
	"github.com/SearchSavior/OpenArc/cli/internal/ui"
)

func newListCmd(a *app) *cobra.Command {
	cmd := &cobra.Command{
		Use:   "list [MODEL_NAME]",
		Short: "List saved model configurations, or remove one.",
		Long: `List saved model configurations, or remove one.

Examples:
  openarc list                    # List all model names
  openarc list model_name --v     # Show metadata for specific model
  openarc list model_name --rm    # Remove a model configuration
  openarc list prune              # Remove stale configs with no .bin/.xml files`,
		Args: cobra.MaximumNArgs(1),
	}
	cmd.Flags().BoolP("verbose", "v", false, "Show config for model_name.")
	cmd.Flags().Bool("rm", false, "Remove a model from config.")
	aliases(cmd, map[string][]string{"verbose": {"v"}, "rm": {"remove"}})

	cmd.RunE = func(cmd *cobra.Command, args []string) error {
		name := ""
		if len(args) == 1 {
			name = args[0]
		}
		verbose, _ := cmd.Flags().GetBool("verbose")
		remove, _ := cmd.Flags().GetBool("rm")
		return runList(a, name, verbose, remove)
	}
	return cmd
}

func runList(a *app, name string, verbose, remove bool) error {
	cfg, err := a.config()
	if err != nil {
		return err
	}
	blockNames := contracts.Get().BlockNames

	if remove {
		if name == "" {
			a.println(ui.Red.Render("Error:"), " model_name is required when using --rm")
			return exit(1)
		}
		if !cfg.HasModel(name) {
			a.println(name, " ", ui.Red.Render("not found"))
			a.println(ui.Yellow.Render("Use 'openarc list' to see available configurations."))
			return exit(1)
		}
		if ok, err := cfg.RemoveModel(name); !ok || err != nil {
			a.println(ui.Red.Render("Failed to remove model configuration:"), " ", name)
			if err != nil {
				a.println(err.Error())
			}
			return exit(1)
		}
		a.println(ui.Green.Render("Model configuration removed:"), " ", name)
		return nil
	}

	names := cfg.ModelNames()
	if len(names) == 0 {
		a.println(ui.Yellow.Render("No model configurations found."))
		a.println(ui.Dim.Render("Use 'openarc add' or add a model entry to config.yaml to get started."))
		return nil
	}

	// Reserved word: openarc list prune
	if name == "prune" && !verbose {
		type stale struct{ name, path string }
		var found []stale
		for _, n := range names {
			mc, _ := cfg.ModelConfig(n, blockNames)
			path, _ := mc["model_path"].(string)
			if !modelfiles.HasBinOrXML(path) {
				found = append(found, stale{n, path})
			}
		}
		if len(found) == 0 {
			a.println(ui.Green.Render("No stale model configurations found."))
			return nil
		}
		a.println(ui.Yellow.Render(fmt.Sprintf("Found %d stale model configuration(s):", len(found))))
		for _, s := range found {
			a.println("  ", ui.Cyan.Render(s.name), " ", ui.Dim.Render(fmt.Sprintf("(model_path: %s)", s.path)))
		}
		if !ui.Confirm(a.in, a.out, "Delete these entries from config?", false) {
			a.println(ui.Blue.Render("Prune cancelled."))
			return nil
		}
		removed := 0
		for _, s := range found {
			if ok, err := cfg.RemoveModel(s.name); ok && err == nil {
				removed++
			} else if err != nil {
				a.println(ui.Red.Render("Failed to remove "), s.name, ": ", err.Error())
			}
		}
		a.println(ui.Green.Render("Prune complete."), fmt.Sprintf(" Removed %d/%d entries.", removed, len(found)))
		return nil
	}

	if name != "" && verbose {
		mc, ok := cfg.ModelConfig(name, blockNames)
		if !ok {
			a.println(ui.Red.Render("Model not found:"), " ", name)
			a.println(ui.Yellow.Render("Use 'openarc list' to see available configurations."))
			return exit(1)
		}
		a.println(ui.Panel("", modelDetails(name, mc), ui.Green, 0))
		return nil
	}

	a.println(ui.Blue.Render(fmt.Sprintf("Saved Model Configurations (%d):", len(names))), "\n")
	for _, n := range names {
		a.println("  ", ui.Cyan.Render(n))
	}
	a.println(ui.Dim.Render("Use 'openarc list <model_name> --v' to see model metadata."))
	a.println(ui.Dim.Render("Use 'openarc list <model_name> --rm' to remove a configuration."))
	a.println(ui.Dim.Render("Use 'openarc list prune' to remove stale configurations."))
	return nil
}

func display(v any) string {
	if v == nil {
		return "None"
	}
	return fmt.Sprint(v)
}

func modelDetails(name string, mc map[string]any) string {
	rows := [][2]string{
		{"model_name", ui.Cyan.Render(name)},
		{"model_path", ui.Yellow.Render(display(mc["model_path"]))},
		{"device", ui.Blue.Render(display(mc["device"]))},
		{"engine", ui.Green.Render(display(mc["engine"]))},
		{"model_type", ui.Magenta.Render(display(mc["model_type"]))},
	}
	optional := []struct {
		key   string
		style func(...string) string
	}{
		{"cache_dir", ui.Yellow.Render},
		{"draft_model_path", ui.Red.Render},
		{"draft_device", ui.Red.Render},
		{"num_assistant_tokens", ui.Red.Render},
		{"assistant_confidence_threshold", ui.Red.Render},
		{"tool_call_parser", ui.Cyan.Render},
		{"context_window", ui.Cyan.Render},
	}
	for _, o := range optional {
		if v, ok := mc[o.key]; ok && v != nil && v != "" {
			rows = append(rows, [2]string{o.key, o.style(display(v))})
		}
	}
	if rtc, ok := mc["runtime_config"].(map[string]any); ok && len(rtc) > 0 {
		rows = append(rows, [2]string{"", ""}, [2]string{ui.Yellow.Bold(true).Underline(true).Render("runtime_config"), ""})
		keys := make([]string, 0, len(rtc))
		for k := range rtc {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			rows = append(rows, [2]string{"  " + k, ui.Dim.Render(display(rtc[k]))})
		}
	}
	return ui.KeyValues(rows)
}
