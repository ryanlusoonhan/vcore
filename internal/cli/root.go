/**
 * @file root.go
 * @brief Root command and CLI setup
 *
 * Defines the root command and initializes the Cobra command tree.
 */

package cli

import (
	"fmt"
	"os"

	"github.com/spf13/cobra"
	"github.com/vcore/vcore/internal/inference"
)

var (
	// Version information
	Version   = "0.1.0"
	BuildTime = "unknown"
	GitCommit = "unknown"
)

// rootCmd represents the base command when called without any subcommands
var rootCmd = &cobra.Command{
	Use:   "vcore",
	Short: "V-Core: High-performance Computer Vision inference engine",
	Long: `V-Core is a high-performance Computer Vision inference engine designed
for edge deployment on macOS Apple Silicon, Linux NVIDIA, and ARM devices.

It provides zero-dependency binaries for running Vision-Language Models (VLMs)
and Small Vision Models (SVMs) with hardware-native acceleration.

Examples:
  # Pull a model from the registry
  vcore pull florence2

  # Run inference on an image
  vcore run florence2 --input image.jpg --prompt "describe"

  # List available models
  vcore list
`,
	Version: fmt.Sprintf("%s (build: %s, commit: %s)", Version, BuildTime, GitCommit),
}

// Execute adds all child commands to the root command and sets flags appropriately.
func Execute() error {
	return rootCmd.Execute()
}

func init() {
	// Add commands
	rootCmd.AddCommand(newPullCmd())
	rootCmd.AddCommand(newRunCmd())
	rootCmd.AddCommand(newListCmd())
	rootCmd.AddCommand(newBenchCmd())
	rootCmd.AddCommand(newServeCmd())
	rootCmd.AddCommand(newVersionCmd())

	// Global flags
	rootCmd.PersistentFlags().StringP("models-dir", "m", "", 
		"Directory for model storage (default: ~/.vcore/models)")
	rootCmd.PersistentFlags().BoolP("verbose", "v", false, 
		"Enable verbose output")
}

// newVersionCmd creates the version command
func newVersionCmd() *cobra.Command {
	return &cobra.Command{
		Use:   "version",
		Short: "Print version information",
		Run: func(cmd *cobra.Command, args []string) {
			fmt.Printf("V-Core version %s\n", Version)
			fmt.Printf("Build time: %s\n", BuildTime)
			fmt.Printf("Git commit: %s\n", GitCommit)
			
			// Print platform info
			provider := inference.GetRecommendedProvider()
			fmt.Printf("Platform: %s\n", inference.GetPlatformInfo())
			fmt.Printf("Recommended provider: %s\n", inference.ProviderToString(provider))
		},
	}
}

// getModelsDir returns the models directory from flags or default
func getModelsDir(cmd *cobra.Command) string {
	dir, _ := cmd.Flags().GetString("models-dir")
	if dir != "" {
		return dir
	}
	
	// Default: ~/.vcore/models
	home, err := os.UserHomeDir()
	if err != nil {
		return "./models"
	}
	return home + "/.vcore/models"
}
