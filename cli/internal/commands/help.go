package commands

import (
	"fmt"
	"strings"

	"github.com/charmbracelet/lipgloss"
	"github.com/spf13/cobra"
	"github.com/spf13/pflag"

	"github.com/SearchSavior/OpenArc/cli/internal/ui"
)

const banner = ` _____                   ___
|  _  |                 / _ \
| | | |_ __   ___ _ __ / /_\ \_ __ ___
| | | | '_ \ / _ \ '_ \|  _  | '__/ __|
\ \_/ / |_) |  __/ | | | | | | | | (__
 \___/| .__/ \___|_| |_\_| |_/_|  \___|
      | |
      |_|`

// flagGroup is one --help panel listing the named flags. A flag may appear
// in several groups (`openarc add` lists a field under every config.yaml key
// that accepts it).
type flagGroup struct {
	Title string
	Flags []string
}

// flagGroups holds per-command panels; commands without an entry get a
// single "Options" panel.
var flagGroups = map[*cobra.Command][]flagGroup{}

// maxHelpWidth keeps help readable on very wide terminals.
const maxHelpWidth = 120

func renderHelp(cmd *cobra.Command) string {
	width := min(ui.Width(), maxHelpWidth)
	var b strings.Builder

	if !cmd.HasParent() {
		b.WriteString(ui.Blue.Render(banner) + "\n\n")
		b.WriteString(" You know who ELSE uses OpenArc?\n\n")
	}

	b.WriteString(" " + ui.Yellow.Render("Usage:") + " " + ui.Bold.Render(usageLine(cmd)) + "\n\n")

	desc := cmd.Long
	if desc == "" {
		desc = cmd.Short
	}
	if desc != "" {
		for _, line := range strings.Split(strings.TrimSpace(desc), "\n") {
			b.WriteString(strings.TrimRight(" "+line, " ") + "\n")
		}
		b.WriteString("\n")
	}

	for _, g := range groupsFor(cmd) {
		if body := renderFlags(cmd, g.Flags, width-4); body != "" {
			b.WriteString(ui.Panel(g.Title, body, ui.Dim, width) + "\n")
		}
	}

	if subs := visibleSubcommands(cmd); len(subs) > 0 {
		b.WriteString(ui.Panel("Commands", renderCommands(subs, width-4), ui.Red, width) + "\n")
	}
	return b.String()
}

func usageLine(cmd *cobra.Command) string {
	line := cmd.CommandPath()
	if cmd.HasAvailableFlags() {
		line += " [OPTIONS]"
	}
	if visibleSubcommandsCount(cmd) > 0 {
		line += " COMMAND [ARGS]..."
	}
	if _, args, ok := strings.Cut(cmd.Use, " "); ok {
		line += " " + args
	}
	return line
}

func groupsFor(cmd *cobra.Command) []flagGroup {
	if groups, ok := flagGroups[cmd]; ok {
		return groups
	}
	var names []string
	cmd.Flags().VisitAll(func(f *pflag.Flag) {
		if !f.Hidden {
			names = append(names, f.Name)
		}
	})
	return []flagGroup{{Title: "Options", Flags: names}}
}

func visibleSubcommands(cmd *cobra.Command) []*cobra.Command {
	var subs []*cobra.Command
	for _, c := range cmd.Commands() {
		if c.IsAvailableCommand() && c.Name() != "help" {
			subs = append(subs, c)
		}
	}
	return subs
}

func visibleSubcommandsCount(cmd *cobra.Command) int { return len(visibleSubcommands(cmd)) }

// rowStyles cycle down the commands panel.
var rowStyles = []lipgloss.Style{ui.Magenta, ui.Yellow, ui.Cyan, ui.Green}

func renderCommands(subs []*cobra.Command, width int) string {
	nameWidth := 0
	for _, c := range subs {
		nameWidth = max(nameWidth, len(c.Name()))
	}
	descWidth := max(width-nameWidth-2, 20)
	rows := make([]string, len(subs))
	for i, c := range subs {
		style := rowStyles[i%len(rowStyles)]
		name := ui.Bold.Inherit(style).Width(nameWidth + 2).Render(c.Name())
		desc := style.Width(descWidth).Render(c.Short)
		rows[i] = lipgloss.JoinHorizontal(lipgloss.Top, name, desc)
	}
	return strings.Join(rows, "\n")
}

func flagNames(f *pflag.Flag) string {
	names := []string{"--" + f.Name}
	for _, alt := range f.Annotations[annAliases] {
		names = append(names, "--"+alt)
	}
	if f.Shorthand != "" {
		names = append(names, "-"+f.Shorthand)
	}
	return strings.Join(names, ", ")
}

func flagMetavar(f *pflag.Flag) string {
	if mv := f.Annotations[annMetavar]; len(mv) > 0 {
		return mv[0]
	}
	if len(f.Annotations[annChoices]) > 0 {
		return "CHOICE"
	}
	switch f.Value.Type() {
	case "string":
		return "TEXT"
	case "int", "intSlice":
		return "INTEGER"
	case "float64":
		return "FLOAT"
	}
	return "" // bool and count flags take no value
}

func isRequired(f *pflag.Flag) bool {
	vals := f.Annotations[cobra.BashCompOneRequiredFlag]
	return len(vals) > 0 && vals[0] == "true"
}

func flagHelp(f *pflag.Flag) string {
	parts := []string{f.Usage}
	if c := f.Annotations[annChoices]; len(c) > 0 {
		parts = append(parts, ui.Dim.Render("["+strings.Join(c, " | ")+"]"))
	}
	if d := f.Annotations[annDefault]; len(d) > 0 {
		parts = append(parts, ui.Dim.Render("[default: "+d[0]+"]"))
	}
	if isRequired(f) {
		parts = append(parts, ui.Red.Render("[required]"))
	}
	return strings.TrimSpace(strings.Join(parts, " "))
}

func renderFlags(cmd *cobra.Command, names []string, width int) string {
	var flags []*pflag.Flag
	for _, n := range names {
		if f := cmd.Flags().Lookup(n); f != nil && !f.Hidden {
			flags = append(flags, f)
		}
	}
	if len(flags) == 0 {
		return ""
	}
	nameWidth, metaWidth := 0, 0
	for _, f := range flags {
		nameWidth = max(nameWidth, lipgloss.Width(flagNames(f)))
		metaWidth = max(metaWidth, len(flagMetavar(f)))
	}
	nameWidth = min(nameWidth, 40)
	helpWidth := width - (nameWidth + 2) - (metaWidth + 2)

	rows := make([]string, len(flags))
	if helpWidth < 30 {
		// Too narrow for three columns: put the help under the flag.
		for i, f := range flags {
			head := ui.Cyan.Bold(true).Render(flagNames(f))
			if mv := flagMetavar(f); mv != "" {
				head += " " + ui.Yellow.Bold(true).Render(mv)
			}
			help := lipgloss.NewStyle().Width(width - 4).Render(flagHelp(f))
			rows[i] = head + "\n" + lipgloss.NewStyle().PaddingLeft(4).Render(help)
		}
		return strings.Join(rows, "\n")
	}
	for i, f := range flags {
		name := ui.Cyan.Bold(true).Width(nameWidth + 2).Render(flagNames(f))
		meta := ui.Yellow.Bold(true).Width(metaWidth + 2).Render(flagMetavar(f))
		help := lipgloss.NewStyle().Width(helpWidth).Render(flagHelp(f))
		rows[i] = lipgloss.JoinHorizontal(lipgloss.Top, name, meta, help)
	}
	return strings.Join(rows, "\n")
}

// mustFlag panics on a programming error: a group naming a missing flag.
func mustFlag(cmd *cobra.Command, name string) {
	if cmd.Flags().Lookup(name) == nil {
		panic(fmt.Sprintf("%s: help group names unknown flag --%s", cmd.CommandPath(), name))
	}
}
