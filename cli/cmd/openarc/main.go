// Command openarc is the OpenArc command-line interface.
package main

import (
	"context"
	"os"
	"os/signal"

	"github.com/SearchSavior/OpenArc/cli/internal/commands"
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	code := commands.Execute(ctx, os.Args[1:])
	stop()
	os.Exit(code)
}
