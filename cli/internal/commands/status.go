package commands

import (
	"fmt"

	"github.com/spf13/cobra"

	"github.com/SearchSavior/OpenArc/cli/internal/ui"
)

// statusModel is one entry of GET /openarc/status.
type statusModel struct {
	ModelName     string         `json:"model_name"`
	Device        string         `json:"device"`
	ModelType     string         `json:"model_type"`
	Engine        string         `json:"engine"`
	Status        string         `json:"status"`
	TimeLoaded    string         `json:"time_loaded"`
	RuntimeConfig map[string]any `json:"runtime_config"`
	ErrorMessage  string         `json:"error_message"`
}

type statusResponse struct {
	Models            []statusModel `json:"models"`
	TotalLoadedModels int           `json:"total_loaded_models"`
}

func newStatusCmd(a *app) *cobra.Command {
	return &cobra.Command{
		Use:   "status",
		Short: "GET Status of loaded models.",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			c, err := a.client()
			if err != nil {
				return err
			}
			a.println(ui.Blue.Render("Getting model status..."))
			resp, err := c.Get(cmd.Context(), "/openarc/status")
			if err != nil {
				a.requestFailed(err)
				return exit(1)
			}
			if !resp.OK() {
				a.println(ui.Red.Render(fmt.Sprintf("Error getting status: %d", resp.Status)))
				a.println(ui.Red.Render("Response:"), " ", detail(resp))
				return exit(1)
			}
			var status statusResponse
			if err := resp.JSON(&status); err != nil {
				a.println(ui.Red.Render(err.Error()))
				return exit(1)
			}
			if len(status.Models) == 0 {
				a.println(ui.Yellow.Render("No models currently loaded."))
				return nil
			}
			cols := []ui.Column{
				{Header: "model_name", Style: ui.Cyan, Width: 20},
				{Header: "device", Style: ui.Blue, Width: 10},
				{Header: "model_type", Style: ui.Magenta, Width: 15},
				{Header: "engine", Style: ui.Green, Width: 10},
				{Header: "status", Style: ui.Yellow, Width: 10},
				{Header: "time_loaded", Style: ui.Dim, Width: 20},
			}
			rows := make([][]string, len(status.Models))
			for i, m := range status.Models {
				rows[i] = []string{m.ModelName, m.Device, m.ModelType, m.Engine, m.Status, m.TimeLoaded}
			}
			a.println(ui.Table(cols, rows, fmt.Sprintf("Loaded Models (%d)", status.TotalLoadedModels)))
			for _, m := range status.Models {
				if m.ErrorMessage != "" {
					a.println(ui.Red.Render(m.ModelName+": "), m.ErrorMessage)
				}
			}
			a.println("\n", ui.Green.Render(fmt.Sprintf("Total models loaded: %d", status.TotalLoadedModels)))
			return nil
		},
	}
}
