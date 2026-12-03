// Package commands implements the openarc command tree.
package commands

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/spf13/cobra"
	"github.com/spf13/pflag"

	"github.com/SearchSavior/OpenArc/cli/internal/client"
	"github.com/SearchSavior/OpenArc/cli/internal/config"
	"github.com/SearchSavior/OpenArc/cli/internal/project"
	"github.com/SearchSavior/OpenArc/cli/internal/ui"
)

// app carries what every command shares.
type app struct {
	in     io.Reader
	out    io.Writer
	errOut io.Writer

	cfg *config.Config
}

// config loads config.yaml once, printing ${VAR} warnings to stderr.
func (a *app) config() (*config.Config, error) {
	if a.cfg != nil {
		return a.cfg, nil
	}
	path, err := project.ConfigFile()
	if err != nil {
		return nil, setup(err)
	}
	cfg, err := config.Load(path)
	if err != nil {
		return nil, setup(err)
	}
	for _, w := range cfg.Warnings {
		fmt.Fprintln(a.errOut, ui.Yellow.Render(w))
	}
	a.cfg = cfg
	return cfg, nil
}

// client returns a server client addressed from config.yaml's server block.
func (a *app) client() (*client.Client, error) {
	cfg, err := a.config()
	if err != nil {
		return nil, err
	}
	return client.New(cfg.BaseURL()), nil
}

func (a *app) println(parts ...string) { fmt.Fprintln(a.out, strings.Join(parts, "")) }

// requestFailed reports a request that got no HTTP response.
func (a *app) requestFailed(err error) {
	if errors.Is(err, context.Canceled) {
		a.println(ui.Yellow.Render("Cancelled."))
		return
	}
	a.println(ui.Red.Render("Request failed: "), err.Error())
	a.println(ui.Dim.Render("Is the server running? Start it with 'openarc serve start'."))
}

// detail extracts FastAPI's {"detail": ...} from an error response, falling
// back to the raw body.
func detail(resp *client.Response) string {
	var body struct {
		Detail any `json:"detail"`
	}
	if json.Unmarshal(resp.Body, &body) == nil && body.Detail != nil {
		if s, ok := body.Detail.(string); ok {
			return s
		}
		if data, err := json.Marshal(body.Detail); err == nil {
			return string(data)
		}
	}
	return resp.Text()
}

// ExitError ends the process with Code after the command printed its own
// message.
type ExitError struct{ Code int }

func (e *ExitError) Error() string { return fmt.Sprintf("exit status %d", e.Code) }

func exit(code int) error { return &ExitError{code} }

// NewRoot builds the command tree. Output goes to the given writers so tests
// can capture it.
func NewRoot(in io.Reader, out, errOut io.Writer) *cobra.Command {
	a := &app{in: in, out: out, errOut: errOut}

	root := &cobra.Command{
		Use:   "openarc",
		Short: "Use this application to interface with the OpenArc server.",
		Long: `Use this application to interface with the OpenArc server.

Features:
  • Start the OpenArc server.
  • Load models into the OpenArc server.
  • List models from saved configurations.
  • Check the status of loaded models.
  • Unload models.
  • Benchmark model performance.
  • Query device properties.
  • Query installed devices.

To get started add --help to one of the commands below to view its documentation.`,
		SilenceErrors: true,
		SilenceUsage:  true,
		Args:          cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			return cmd.Help()
		},
	}
	root.CompletionOptions.HiddenDefaultCmd = true
	root.SetIn(in)
	root.SetOut(out)
	root.SetErr(errOut)
	root.SetHelpFunc(func(cmd *cobra.Command, _ []string) {
		fmt.Fprint(cmd.OutOrStdout(), renderHelp(cmd))
	})
	root.SetFlagErrorFunc(func(cmd *cobra.Command, err error) error {
		return &usageError{cmd: cmd, err: err}
	})

	root.AddCommand(
		newAddCmd(a),
		newBenchCmd(a),
		newListCmd(a),
		newLoadCmd(a),
		newServeCmd(a),
		newStatusCmd(a),
		newToolCmd(a),
		newUnloadCmd(a),
	)
	keepFlagOrder(root)
	return root
}

// keepFlagOrder lists flags in declaration order in --help.
func keepFlagOrder(cmd *cobra.Command) {
	cmd.Flags().SortFlags = false
	for _, sub := range cmd.Commands() {
		keepFlagOrder(sub)
	}
}

// usageError is a command-line mistake: bad flag, missing argument.
type usageError struct {
	cmd *cobra.Command
	err error
}

func (e *usageError) Error() string { return e.err.Error() }

// setupError is a failure outside the command line itself, such as an
// unreadable config.yaml: reported without a --help hint, exit status 1.
type setupError struct{ err error }

func (e *setupError) Error() string { return e.err.Error() }
func (e *setupError) Unwrap() error { return e.err }

func setup(err error) error {
	if err == nil {
		return nil
	}
	return &setupError{err}
}

// Execute runs the CLI and returns the process exit code.
func Execute(ctx context.Context, args []string) int {
	return Run(ctx, args, os.Stdin, os.Stdout, os.Stderr)
}

// Run is Execute with explicit streams.
func Run(ctx context.Context, args []string, in io.Reader, out, errOut io.Writer) int {
	root := NewRoot(in, out, errOut)
	root.SetArgs(args)
	cmd, err := root.ExecuteContextC(ctx)
	if err == nil {
		return 0
	}
	var exitErr *ExitError
	if errors.As(err, &exitErr) {
		return exitErr.Code
	}
	fmt.Fprintln(errOut, ui.Red.Render("Error: ")+err.Error())
	var serr *setupError
	if errors.As(err, &serr) {
		return 1
	}
	// Anything else is a usage error: unknown command or flag, wrong argument
	// count, missing required flag, invalid choice.
	var uerr *usageError
	if errors.As(err, &uerr) {
		cmd = uerr.cmd
	}
	if cmd != nil {
		fmt.Fprintln(errOut, ui.Dim.Render(fmt.Sprintf("Try '%s --help' for help.", cmd.CommandPath())))
	}
	return 2
}

// ---- flag metadata used by the help renderer ----

const (
	annAliases = "openarc_aliases"
	annChoices = "openarc_choices"
	annMetavar = "openarc_metavar"
	annDefault = "openarc_default"
)

func annotate(fs *pflag.FlagSet, name, key string, values ...string) {
	f := fs.Lookup(name)
	if f.Annotations == nil {
		f.Annotations = map[string][]string{}
	}
	f.Annotations[key] = append(f.Annotations[key], values...)
}

// aliases lets each alias spell its flag (--mn for --model-name), the way
// click accepted several long names for one option.
func aliases(cmd *cobra.Command, canonical map[string][]string) {
	lookup := map[string]string{}
	for name, alts := range canonical {
		annotate(cmd.Flags(), name, annAliases, alts...)
		for _, alt := range alts {
			lookup[alt] = name
		}
	}
	cmd.Flags().SetNormalizeFunc(func(_ *pflag.FlagSet, name string) pflag.NormalizedName {
		if c, ok := lookup[name]; ok {
			return pflag.NormalizedName(c)
		}
		return pflag.NormalizedName(name)
	})
}

func choices(cmd *cobra.Command, name string, values []string) {
	annotate(cmd.Flags(), name, annChoices, values...)
}

func showDefault(cmd *cobra.Command, name string) {
	annotate(cmd.Flags(), name, annDefault, cmd.Flags().Lookup(name).DefValue)
}

func metavar(cmd *cobra.Command, name, value string) {
	annotate(cmd.Flags(), name, annMetavar, value)
}

func required(cmd *cobra.Command, names ...string) {
	for _, n := range names {
		_ = cmd.MarkFlagRequired(n)
	}
}

// checkChoice validates a flag restricted to fixed values.
func checkChoice(cmd *cobra.Command, name, value string, allowed []string) error {
	for _, v := range allowed {
		if v == value {
			return nil
		}
	}
	return &usageError{cmd: cmd, err: fmt.Errorf("invalid value for --%s: %q is not one of %s",
		name, value, strings.Join(allowed, ", "))}
}
