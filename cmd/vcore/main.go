/**
 * @file main.go
 * @brief V-Core CLI entry point
 *
 * The main entry point for the vcore command-line interface.
 * Uses Cobra framework for command management.
 */

package main

import (
	"fmt"
	"os"

	"github.com/vcore/vcore/internal/cli"
)

func main() {
	if err := cli.Execute(); err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
}
