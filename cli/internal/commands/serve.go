package commands

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"os/signal"
	"strconv"
	"strings"
	"syscall"

	"github.com/spf13/cobra"

	"github.com/SearchSavior/OpenArc/cli/internal/project"
	"github.com/SearchSavior/OpenArc/cli/internal/ui"
)

func newServeCmd(a *app) *cobra.Command {
	serve := &cobra.Command{
		Use:   "serve",
		Short: "Start the OpenArc server.",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			return cmd.Help()
		},
	}

	start := &cobra.Command{
		Use:   "start [STARTUP_MODELS]...",
		Short: "Start the OpenArc server.",
		Long: `Start the OpenArc server.

Runs the Python server (python -m src.server.launch) from the OpenArc project
with the project's .venv interpreter; set OPENARC_PYTHON to use another one.

Examples:
  openarc serve start
  openarc serve start --load-models model1 model2
  openarc serve start --lm Dolphin-X1 kokoro whisper`,
	}
	f := start.Flags()
	f.String("host", "0.0.0.0", "Host to bind the server to.")
	f.Int("port", 8000, "Port to bind the server to.")
	f.String("load-models", "", "Load models on startup. Specify once followed by space-separated model names.")
	f.Bool("use-api-key", false, "Require OPENARC_API_KEY for all requests.")
	f.CountP("verbose", "v", "Increase verbosity: -v warnings, -vv info + HTTP requests, -vvv debug, -vvvv debug incl. third-party libraries.")
	showDefault(start, "host")
	showDefault(start, "port")
	aliases(start, map[string][]string{"load-models": {"lm"}})
	start.RunE = func(cmd *cobra.Command, args []string) error { return runServeStart(a, cmd, args) }

	serve.AddCommand(start)
	return serve
}

func runServeStart(a *app, cmd *cobra.Command, startupModels []string) error {
	f := cmd.Flags()
	host, _ := f.GetString("host")
	port, _ := f.GetInt("port")
	loadModels, _ := f.GetString("load-models")
	useAPIKey, _ := f.GetBool("use-api-key")
	verbose, _ := f.GetCount("verbose")

	root, err := project.Root()
	if err != nil {
		return setup(err)
	}
	python, err := project.Python(root)
	if err != nil {
		return setup(err)
	}
	cfg, err := a.config()
	if err != nil {
		return err
	}
	env := os.Environ()

	// config.yaml is never rewritten here: it is hand-authored and may carry
	// comments and ${VAR} references.
	a.println(ui.Dim.Render("Using configuration: " + cfg.Path))

	var models []string
	if loadModels != "" {
		models = append(models, loadModels)
	}
	models = append(models, startupModels...)
	if len(models) > 0 {
		var missing []string
		for _, m := range models {
			if !cfg.HasModel(m) {
				missing = append(missing, m)
			}
		}
		if len(missing) > 0 {
			a.println(ui.Yellow.Render("Warning: Models not in config (will be skipped):"))
			for _, m := range missing {
				a.println("   • ", m)
			}
			a.println(ui.Dim.Render("Use 'openarc list' to see saved configurations."), "\n")
		}
		env = append(env, "OPENARC_STARTUP_MODELS="+strings.Join(models, ","))
		a.println(ui.Blue.Render("Models to load on startup:"), " ", strings.Join(models, ", "), "\n")
	}

	if useAPIKey {
		if os.Getenv("OPENARC_API_KEY") == "" {
			a.println(ui.Red.Render("Error: You chose to require an API key but OPENARC_API_KEY has not been set."))
			return exit(1)
		}
		env = append(env, "OPENARC_API_KEY_REQUIRED=true")
		a.println(ui.Blue.Render("OPENARC_API_KEY_REQUIRED="), ui.Green.Render("True"), " ",
			ui.Dim.Render("[Clients connecting to the server must authenticate with OPENARC_API_KEY]"))
	} else {
		env = append(env, "OPENARC_API_KEY_REQUIRED=false")
		a.println(ui.Blue.Render("OPENARC_API_KEY_REQUIRED="), ui.Yellow.Render("False"), " ",
			ui.Dim.Render("[Clients do not need to authenticate.]"))
	}

	a.println(ui.Green.Render(fmt.Sprintf("Starting OpenArc server on %s:%d", host, port)))

	pyArgs := []string{"-m", "src.server.launch", "--host", host, "--port", strconv.Itoa(port)}
	if verbose > 0 {
		pyArgs = append(pyArgs, "-"+strings.Repeat("v", verbose))
	}
	server := exec.Command(python, pyArgs...)
	server.Dir = root
	server.Env = env
	server.Stdin, server.Stdout, server.Stderr = os.Stdin, os.Stdout, os.Stderr

	// The server shares our terminal, so Ctrl-C reaches it directly; forward
	// termination signals sent only to us (docker stop, kill) and wait for it
	// to shut down cleanly.
	signals := make(chan os.Signal, 1)
	signal.Notify(signals, os.Interrupt, syscall.SIGTERM)
	defer signal.Stop(signals)

	if err := server.Start(); err != nil {
		a.println(ui.Red.Render("Failed to start the server: "), err.Error())
		return exit(1)
	}
	done := make(chan error, 1)
	go func() { done <- server.Wait() }()
	for {
		select {
		case sig := <-signals:
			if sig != os.Interrupt {
				_ = server.Process.Signal(sig)
			}
		case err := <-done:
			var exitErr *exec.ExitError
			if errors.As(err, &exitErr) {
				if code := exitErr.ExitCode(); code > 0 {
					return exit(code)
				}
				return exit(1) // killed by a signal
			}
			return err
		}
	}
}
