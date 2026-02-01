/**
 * @file pull.go
 * @brief Pull command implementation
 *
 * Implements the `vcore pull` command for downloading models
 * from HuggingFace Hub.
 */

package cli

import (
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"

	"github.com/spf13/cobra"
	"github.com/schollz/progressbar/v3"
	"github.com/vcore/vcore/internal/registry"
)

// newPullCmd creates the pull command
func newPullCmd() *cobra.Command {
	var (
		force bool
	)

	cmd := &cobra.Command{
		Use:   "pull <model>",
		Short: "Download a model from the registry",
		Long: `Download a model from the HuggingFace Hub or V-Core registry.

Available models:
  florence2, florence2-base    Microsoft Florence-2 Base (1.5GB RAM)
  florence2-large              Microsoft Florence-2 Large (2.2GB RAM)
  yolov11-nano                 YOLOv11 Nano (fast detection)
  yolov11-small                YOLOv11 Small (balanced)
  moondream2                   Tiny VLM for edge devices

Examples:
  vcore pull florence2
  vcore pull florence2-large --force
`,
		Args: cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			modelID := args[0]
			modelsDir := getModelsDir(cmd)
			verbose, _ := cmd.Flags().GetBool("verbose")

			return runPull(modelID, modelsDir, force, verbose)
		},
	}

	cmd.Flags().BoolVarP(&force, "force", "f", false, 
		"Force re-download even if model exists")

	return cmd
}

// runPull executes the pull command
func runPull(modelID, modelsDir string, force, verbose bool) error {
	// Initialize registry
	reg := registry.New(modelsDir)
	
	// Get model info
	info, err := reg.GetModelInfo(modelID)
	if err != nil {
		return fmt.Errorf("model '%s' not found in registry: %w", modelID, err)
	}

	fmt.Printf("Pulling %s (%s)...\n", info.Name, info.ID)
	fmt.Printf("Description: %s\n", info.Description)
	fmt.Printf("Memory required: ~%d MB\n", info.MemoryRequiredMB)
	fmt.Printf("Disk size: ~%d MB\n", info.DiskSizeMB)
	fmt.Println()

	// Check if already installed
	if !force && reg.IsModelInstalled(info.ID) {
		fmt.Printf("Model '%s' is already installed. Use --force to re-download.\n", modelID)
		return nil
	}

	// Create model directory
	modelDir := filepath.Join(modelsDir, info.ID)
	if err := os.MkdirAll(modelDir, 0755); err != nil {
		return fmt.Errorf("failed to create model directory: %w", err)
	}

	// Download model files
	// For Phase 1, we support downloading from HuggingFace Hub
	if info.HFRepo != "" {
		if err := reg.DownloadModel(info.ID, verbose); err != nil {
			return fmt.Errorf("failed to download model: %w", err)
		}
	}

	// Mark as installed
	if err := reg.MarkInstalled(info.ID); err != nil {
		return fmt.Errorf("failed to update registry: %w", err)
	}

	// Print success message with the format specified in the task
	// 'Florence-2-base downloaded successfully to ~/.vcore/models/florence2'
	fmt.Printf("\n✓ %s downloaded successfully to %s\n", info.Name, modelDir)

	return nil
}

// downloadFile downloads a single file with progress bar
func downloadFile(url, destPath string, verbose bool) error {
	resp, err := http.Get(url)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("HTTP %d", resp.StatusCode)
	}

	// Create destination file
	out, err := os.Create(destPath)
	if err != nil {
		return err
	}
	defer out.Close()

	// Get content length for progress bar
	contentLength := resp.ContentLength

	if verbose && contentLength > 0 {
		// Create progress bar
		bar := progressbar.NewOptions64(
			contentLength,
			progressbar.OptionSetDescription(filepath.Base(destPath)),
			progressbar.OptionSetWriter(os.Stdout),
			progressbar.OptionShowBytes(true),
			progressbar.OptionSetWidth(40),
			progressbar.OptionThrottle(100),
			progressbar.OptionShowCount(),
			progressbar.OptionClearOnFinish(),
		)

		_, err = io.Copy(io.MultiWriter(out, bar), resp.Body)
	} else {
		_, err = io.Copy(out, resp.Body)
	}

	return err
}

// normalizeModelID normalizes model aliases
func normalizeModelID(id string) string {
	id = strings.ToLower(id)
	
	switch id {
	case "florence2", "florence-2":
		return "florence2-base"
	case "yolo", "yolov11":
		return "yolov11-nano"
	default:
		return id
	}
}
