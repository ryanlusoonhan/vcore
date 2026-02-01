/**
 * @file run.go
 * @brief Run command implementation
 *
 * Implements the `vcore run` command for running inference on images.
 */

package cli

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/spf13/cobra"
	"github.com/vcore/vcore/internal/inference"
	"github.com/vcore/vcore/internal/registry"
)

// newRunCmd creates the run command
func newRunCmd() *cobra.Command {
	var (
		inputPath   string
		prompt      string
		task        string
		provider    string
		maxTokens   int
		outputJSON  bool
		showPreview bool
	)

	cmd := &cobra.Command{
		Use:   "run <model>",
		Short: "Run inference on an image or video stream",
		Long: `Run vision inference on an image, video file, or camera stream.

Supported tasks:
  caption              Generate image caption
  detailed_caption     Generate detailed caption
  ocr                  Extract text from image
  object_detection     Detect objects in image
  vqa                  Visual question answering (use --prompt)

Examples:
  # Caption an image
  vcore run florence2 --input image.jpg

  # OCR on an image
  vcore run florence2 --input document.png --task ocr

  # Visual Q&A
  vcore run florence2 --input image.jpg --task vqa --prompt "What color is the car?"

  # Use specific provider
  vcore run florence2 --input image.jpg --provider coreml
`,
		Args: cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			modelID := args[0]
			modelsDir := getModelsDir(cmd)
			verbose, _ := cmd.Flags().GetBool("verbose")

			return runInference(modelID, modelsDir, InferenceOptions{
				InputPath:   inputPath,
				Prompt:      prompt,
				Task:        task,
				Provider:    provider,
				MaxTokens:   maxTokens,
				OutputJSON:  outputJSON,
				ShowPreview: showPreview,
				Verbose:     verbose,
			})
		},
	}

	cmd.Flags().StringVarP(&inputPath, "input", "i", "", 
		"Input image path (required)")
	cmd.Flags().StringVarP(&prompt, "prompt", "p", "", 
		"Prompt for VQA or custom task")
	cmd.Flags().StringVarP(&task, "task", "t", "caption", 
		"Task to perform (caption, ocr, object_detection, vqa)")
	cmd.Flags().StringVar(&provider, "provider", "", 
		"Execution provider (coreml, cpu, auto)")
	cmd.Flags().IntVar(&maxTokens, "max-tokens", 512, 
		"Maximum tokens to generate")
	cmd.Flags().BoolVar(&outputJSON, "json", false, 
		"Output results as JSON")
	cmd.Flags().BoolVar(&showPreview, "preview", false, 
		"Show live preview (for video streams)")

	cmd.MarkFlagRequired("input")

	return cmd
}

// InferenceOptions contains options for inference
type InferenceOptions struct {
	InputPath   string
	Prompt      string
	Task        string
	Provider    string
	MaxTokens   int
	OutputJSON  bool
	ShowPreview bool
	Verbose     bool
}

// runInference executes the inference
func runInference(modelID, modelsDir string, opts InferenceOptions) error {
	// Initialize registry
	reg := registry.New(modelsDir)

	// Get model info
	info, err := reg.GetModelInfo(modelID)
	if err != nil {
		return fmt.Errorf("model '%s' not found: %w", modelID, err)
	}

	// Check if model is installed
	if !reg.IsModelInstalled(info.ID) {
		return fmt.Errorf("model '%s' is not installed. Run 'vcore pull %s' first", modelID, modelID)
	}

	// Get model path
	modelPath := filepath.Join(modelsDir, info.ID)

	if opts.Verbose {
		fmt.Printf("Model: %s\n", info.Name)
		fmt.Printf("Path: %s\n", modelPath)
		fmt.Printf("Task: %s\n", opts.Task)
		fmt.Printf("Input: %s\n", opts.InputPath)
		fmt.Println()
	}

	// Determine provider
	provider := inference.ProviderFromString(opts.Provider)
	if provider == inference.ProviderAuto {
		provider = inference.GetRecommendedProvider()
	}

	// Create inference engine
	config := inference.EngineConfig{
		ModelPath:  modelPath,
		Provider:   provider,
		Task:       opts.Task,
		MaxTokens:  opts.MaxTokens,
		Temperature: 0.0, // Greedy for deterministic results
	}

	engine, err := inference.NewEngine(config)
	if err != nil {
		return fmt.Errorf("failed to create inference engine: %w", err)
	}
	defer engine.Close()

	if opts.Verbose {
		fmt.Printf("Engine initialized with provider: %s\n", inference.ProviderToString(provider))
		fmt.Println("Running inference...")
	}

	// Run inference
	result, err := engine.ProcessImage(opts.InputPath, opts.Prompt)
	if err != nil {
		return fmt.Errorf("inference failed: %w", err)
	}

	// Output results
	if opts.OutputJSON {
		// Pretty print JSON
		var jsonData map[string]interface{}
		if err := json.Unmarshal([]byte(result.JSON), &jsonData); err != nil {
			fmt.Println(result.JSON)
		} else {
			prettyJSON, _ := json.MarshalIndent(jsonData, "", "  ")
			fmt.Println(string(prettyJSON))
		}
	} else {
		// Human-readable output
		printHumanReadable(result)
	}

	return nil
}

// printHumanReadable prints results in human-readable format
func printHumanReadable(result inference.Result) {
	if result.ErrorCode != 0 {
		fmt.Fprintf(os.Stderr, "Error (code %d): %s\n", result.ErrorCode, result.ErrorMessage)
		return
	}

	fmt.Printf("\n%s\n", strings.Repeat("─", 50))
	fmt.Printf("Inference Result\n")
	fmt.Printf("%s\n\n", strings.Repeat("─", 50))

	if result.Text != "" {
		fmt.Printf("📝 Output:\n%s\n\n", result.Text)
	}

	if len(result.Detections) > 0 {
		fmt.Printf("🔍 Detections (%d):\n", len(result.Detections))
		for i, det := range result.Detections {
			fmt.Printf("  %d. %s (%.2f%%)\n", i+1, det.Label, det.Score*100)
			fmt.Printf("     Box: [%.2f, %.2f, %.2f, %.2f]\n", 
				det.Box2D[0], det.Box2D[1], det.Box2D[2], det.Box2D[3])
		}
		fmt.Println()
	}

	fmt.Printf("⏱️  Latency: %.2f ms\n", result.LatencyMs)
	if result.TokensGenerated > 0 {
		fmt.Printf("🚀 Tokens: %d (%.1f tok/s)\n", result.TokensGenerated, result.TokensPerSecond)
	}
}

// newBenchCmd creates the benchmark command
func newBenchCmd() *cobra.Command {
	return &cobra.Command{
		Use:   "bench [model]",
		Short: "Run performance benchmark",
		Long:  `Run a standardized performance benchmark on the specified model.`,
		Args:  cobra.MaximumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			fmt.Println("Benchmark command - not yet implemented")
			return nil
		},
	}
}

// newServeCmd creates the serve command
func newServeCmd() *cobra.Command {
	return &cobra.Command{
		Use:   "serve",
		Short: "Start REST API server",
		Long:  `Start a REST API server for remote inference.`,
		RunE: func(cmd *cobra.Command, args []string) error {
			fmt.Println("Serve command - not yet implemented")
			return nil
		},
	}
}

// newListCmd creates the list command
func newListCmd() *cobra.Command {
	return &cobra.Command{
		Use:   "list",
		Short: "List available models",
		Long:  `List all available models and their installation status.`,
		RunE: func(cmd *cobra.Command, args []string) error {
			modelsDir := getModelsDir(cmd)
			reg := registry.New(modelsDir)

			models := reg.ListAvailableModels()
			
			fmt.Println("Available Models:")
			fmt.Println(strings.Repeat("─", 80))
			fmt.Printf("%-20s %-15s %-10s %s\n", "ID", "Type", "Status", "Description")
			fmt.Println(strings.Repeat("─", 80))

			for _, m := range models {
				status := "not installed"
				if reg.IsModelInstalled(m.ID) {
					status = "installed"
				}
				
				typeStr := modelTypeToString(m.Type)
				
				fmt.Printf("%-20s %-15s %-10s %s\n", 
					m.ID, typeStr, status, m.Description)
			}

			return nil
		},
	}
}

// modelTypeToString converts model type to string
func modelTypeToString(t registry.ModelType) string {
	switch t {
	case registry.ModelFlorence2:
		return "VLM"
	case registry.ModelYOLOv11:
		return "Detection"
	case registry.ModelMoondream2:
		return "VLM"
	default:
		return "Unknown"
	}
}
