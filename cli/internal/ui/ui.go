// Package ui renders the CLI's terminal output: colors, panels, tables, a
// spinner and prompts. Colors use the terminal's 16-color palette (so they
// follow its theme) and are dropped automatically when stdout is not a
// terminal or NO_COLOR is set.
package ui

import (
	"bufio"
	"fmt"
	"io"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/lipgloss/table"
	"golang.org/x/term"
)

// Palette.
var (
	Red     = fg("1")
	Green   = fg("2")
	Yellow  = fg("3")
	Blue    = fg("4")
	Magenta = fg("5")
	Cyan    = fg("6")
	White   = fg("7")
	Dim     = lipgloss.NewStyle().Faint(true)
	Bold    = lipgloss.NewStyle().Bold(true)
	Plain   = lipgloss.NewStyle()
)

func fg(c string) lipgloss.Style { return lipgloss.NewStyle().Foreground(lipgloss.Color(c)) }

// Width is the terminal width of stdout, or 80 when it is not a terminal.
func Width() int {
	if w, _, err := term.GetSize(int(os.Stdout.Fd())); err == nil && w > 0 {
		return w
	}
	return 80
}

// IsTerminal reports whether f is an interactive terminal.
func IsTerminal(f *os.File) bool { return term.IsTerminal(int(f.Fd())) }

// Rule is a horizontal divider.
func Rule(n int) string { return strings.Repeat("─", n) }

// Panel draws body in a rounded box with title set into the top border.
// width <= 0 fits the box to its content; otherwise the box fills width.
func Panel(title, body string, border lipgloss.Style, width int) string {
	color := border.GetForeground()
	box := lipgloss.NewStyle().
		Border(lipgloss.RoundedBorder()).
		BorderTop(false).
		BorderForeground(color).
		Padding(0, 1)

	titleText := ""
	if title != "" {
		titleText = " " + title + " "
	}
	// Room for "╭─" + title + "─╮".
	minInner := lipgloss.Width(titleText) + 2
	switch {
	case width > 0:
		box = box.Width(max(width-2, minInner))
	case lipgloss.Width(body)+2 < minInner:
		box = box.Width(minInner)
	}
	rendered := box.Render(body)

	b := lipgloss.RoundedBorder()
	bc := lipgloss.NewStyle().Foreground(color)
	outer := lipgloss.Width(rendered)
	fill := max(outer-3-lipgloss.Width(titleText), 0)
	top := bc.Render(b.TopLeft+b.Top) + titleText + bc.Render(strings.Repeat(b.Top, fill)+b.TopRight)
	return top + "\n" + rendered
}

// Column describes one table column.
type Column struct {
	Header string
	Style  lipgloss.Style
	Right  bool // right-align
	Width  int  // fixed content width; 0 fits content
}

// Table renders rows under bold headers in a rounded box.
func Table(cols []Column, rows [][]string, title string) string {
	headers := make([]string, len(cols))
	for i, c := range cols {
		headers[i] = c.Header
	}
	t := table.New().
		Border(lipgloss.RoundedBorder()).
		BorderStyle(Dim).
		Headers(headers...).
		Rows(rows...).
		StyleFunc(func(row, col int) lipgloss.Style {
			c := cols[col]
			s := lipgloss.NewStyle().Padding(0, 1)
			if c.Width > 0 {
				s = s.Width(c.Width + 2)
			}
			if c.Right {
				s = s.Align(lipgloss.Right)
			}
			if row == table.HeaderRow {
				return s.Bold(true)
			}
			return s.Inherit(c.Style)
		})
	out := t.Render()
	if title != "" {
		pad := max((lipgloss.Width(out)-lipgloss.Width(title))/2, 0)
		out = strings.Repeat(" ", pad) + Bold.Render(title) + "\n" + out
	}
	return out
}

// KeyValues renders aligned "key  value" rows with no border.
func KeyValues(rows [][2]string) string {
	keyWidth := 0
	for _, r := range rows {
		keyWidth = max(keyWidth, lipgloss.Width(r[0]))
	}
	lines := make([]string, len(rows))
	for i, r := range rows {
		gap := strings.Repeat(" ", keyWidth-lipgloss.Width(r[0])+1)
		lines[i] = strings.TrimRight(r[0]+gap+r[1], " ")
	}
	return strings.Join(lines, "\n")
}

// Confirm asks a yes/no question, returning def on an empty answer.
func Confirm(in io.Reader, out io.Writer, question string, def bool) bool {
	hint := "[y/N]"
	if def {
		hint = "[Y/n]"
	}
	fmt.Fprintf(out, "%s %s: ", question, hint)
	line, err := bufio.NewReader(in).ReadString('\n')
	if err != nil && line == "" {
		fmt.Fprintln(out)
		return def
	}
	switch strings.ToLower(strings.TrimSpace(line)) {
	case "y", "yes":
		return true
	case "n", "no":
		return false
	}
	return def
}

// Spinner shows an animated status line on a terminal. Lines printed through
// it appear above the status line. Disabled spinners only pass lines through.
type Spinner struct {
	out     io.Writer
	enabled bool

	mu   sync.Mutex
	text string
	stop chan struct{}
	done chan struct{}
}

var frames = []string{"⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"}

// StartSpinner starts a spinner on out. Pass enabled=false when out is not a
// terminal.
func StartSpinner(out io.Writer, enabled bool) *Spinner {
	s := &Spinner{out: out, enabled: enabled, stop: make(chan struct{}), done: make(chan struct{})}
	if !enabled {
		close(s.done)
		return s
	}
	go func() {
		defer close(s.done)
		ticker := time.NewTicker(80 * time.Millisecond)
		defer ticker.Stop()
		for i := 0; ; i++ {
			s.mu.Lock()
			fmt.Fprintf(s.out, "\r\033[2K%s %s", Green.Render(frames[i%len(frames)]), s.text)
			s.mu.Unlock()
			select {
			case <-s.stop:
				return
			case <-ticker.C:
			}
		}
	}()
	return s
}

// Set replaces the status text.
func (s *Spinner) Set(text string) {
	s.mu.Lock()
	s.text = text
	s.mu.Unlock()
}

// Println prints a line above the status line.
func (s *Spinner) Println(line string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.enabled {
		fmt.Fprint(s.out, "\r\033[2K")
	}
	fmt.Fprintln(s.out, line)
}

// Stop clears the status line.
func (s *Spinner) Stop() {
	if s.enabled {
		select {
		case <-s.stop:
		default:
			close(s.stop)
		}
	}
	<-s.done
	if s.enabled {
		fmt.Fprint(s.out, "\r\033[2K")
	}
}
