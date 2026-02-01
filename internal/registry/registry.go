/**
 * @file registry.go
 * @brief Model registry implementation in Go
 *
 * Manages model metadata and installation status.
 */

package registry

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"

	"github.com/schollz/progressbar/v3"
)

// ModelType represents the type of model
type ModelType int

const (
	ModelUnknown ModelType = iota
	ModelFlorence2
	ModelYOLOv11
	ModelMoondream2
	ModelFastSAM
)

// ModelInfo contains model metadata
type ModelInfo struct {
	ID               string      `json:"id"`
	Name             string      `json:"name"`
	Description      string      `json:"description"`
	Type             ModelType   `json:"type"`
	HFRepo           string      `json:"hf_repo"`
	HFRevision       string      `json:"hf_revision"`
	ONNXFile         string      `json:"onnx_file"`
	GenAIConfig      string      `json:"genai_config"`
	TokenizerFile    string      `json:"tokenizer_file"`
	MemoryRequiredMB int         `json:"memory_required_mb"`
	DiskSizeMB       int         `json:"disk_size_mb"`
	Version          string      `json:"version"`
	Quantization     string      `json:"quantization"`
}

// Registry manages model metadata
type Registry struct {
	modelsDir string
	models    map[string]ModelInfo
}

// New creates a new registry
func New(modelsDir string) *Registry {
	r := &Registry{
		modelsDir: modelsDir,
		models:    make(map[string]ModelInfo),
	}
	r.registerBuiltinModels()
	return r
}

// registerBuiltinModels registers the built-in model definitions
func (r *Registry) registerBuiltinModels() {
	// Florence-2 Base
	r.models["florence2-base"] = ModelInfo{
		ID:               "florence2-base",
		Name:             "Florence-2 Base",
		Description:      "Microsoft Florence-2 base model for vision-language tasks",
		Type:             ModelFlorence2,
		HFRepo:           "microsoft/Florence-2-base",
		HFRevision:       "main",
		ONNXFile:         "model.onnx",
		GenAIConfig:      "genai_config.json",
		TokenizerFile:    "tokenizer.json",
		MemoryRequiredMB: 1500,
		DiskSizeMB:       800,
		Version:          "1.0",
		Quantization:     "fp16",
	}

	// Florence-2 Large
	r.models["florence2-large"] = ModelInfo{
		ID:               "florence2-large",
		Name:             "Florence-2 Large",
		Description:      "Microsoft Florence-2 large model for vision-language tasks",
		Type:             ModelFlorence2,
		HFRepo:           "microsoft/Florence-2-large",
		HFRevision:       "main",
		ONNXFile:         "model.onnx",
		GenAIConfig:      "genai_config.json",
		TokenizerFile:    "tokenizer.json",
		MemoryRequiredMB: 2200,
		DiskSizeMB:       1500,
		Version:          "1.0",
		Quantization:     "fp16",
	}

	// YOLOv11 Nano
	r.models["yolov11-nano"] = ModelInfo{
		ID:               "yolov11-nano",
		Name:             "YOLOv11 Nano",
		Description:      "Ultralytics YOLOv11 Nano for fast object detection",
		Type:             ModelYOLOv11,
		HFRepo:           "ultralytics/yolo11",
		HFRevision:       "main",
		ONNXFile:         "yolo11n.onnx",
		MemoryRequiredMB: 100,
		DiskSizeMB:       10,
		Version:          "11.0",
		Quantization:     "fp16",
	}

	// YOLOv11 Small
	r.models["yolov11-small"] = ModelInfo{
		ID:               "yolov11-small",
		Name:             "YOLOv11 Small",
		Description:      "Ultralytics YOLOv11 Small for balanced speed/accuracy",
		Type:             ModelYOLOv11,
		HFRepo:           "ultralytics/yolo11",
		HFRevision:       "main",
		ONNXFile:         "yolo11s.onnx",
		MemoryRequiredMB: 150,
		DiskSizeMB:       20,
		Version:          "11.0",
		Quantization:     "fp16",
	}

	// Moondream2
	r.models["moondream2"] = ModelInfo{
		ID:               "moondream2",
		Name:             "Moondream2",
		Description:      "Tiny vision-language model for edge devices",
		Type:             ModelMoondream2,
		HFRepo:           "vikhyatk/moondream2",
		HFRevision:       "main",
		ONNXFile:         "model.onnx",
		GenAIConfig:      "genai_config.json",
		TokenizerFile:    "tokenizer.json",
		MemoryRequiredMB: 800,
		DiskSizeMB:       400,
		Version:          "2.0",
		Quantization:     "fp16",
	}
}

// GetModelInfo returns model info by ID (supports aliases)
func (r *Registry) GetModelInfo(id string) (ModelInfo, error) {
	// Normalize ID
	id = normalizeModelID(id)

	// Try direct lookup
	if info, ok := r.models[id]; ok {
		return info, nil
	}

	// Try aliases
	switch id {
	case "florence2", "florence-2":
		return r.models["florence2-base"], nil
	case "yolo", "yolov11":
		return r.models["yolov11-nano"], nil
	}

	return ModelInfo{}, fmt.Errorf("model not found: %s", id)
}

// ListAvailableModels returns all available models
func (r *Registry) ListAvailableModels() []ModelInfo {
	result := make([]ModelInfo, 0, len(r.models))
	for _, info := range r.models {
		result = append(result, info)
	}
	return result
}

// IsModelInstalled checks if a model is installed
func (r *Registry) IsModelInstalled(id string) bool {
	id = normalizeModelID(id)
	modelDir := filepath.Join(r.modelsDir, id)

	// Check if directory exists
	if _, err := os.Stat(modelDir); os.IsNotExist(err) {
		return false
	}

	// Check for model files
	info, err := r.GetModelInfo(id)
	if err != nil {
		return false
	}

	// Check for ONNX file
	onnxPath := filepath.Join(modelDir, info.ONNXFile)
	if _, err := os.Stat(onnxPath); err == nil {
		return true
	}

	// Try alternative names
	altPaths := []string{
		filepath.Join(modelDir, "model.onnx"),
		filepath.Join(modelDir, "encoder_model.onnx"),
		filepath.Join(modelDir, "decoder_model_merged.onnx"),
	}

	for _, path := range altPaths {
		if _, err := os.Stat(path); err == nil {
			return true
		}
	}

	return false
}

// MarkInstalled marks a model as installed
func (r *Registry) MarkInstalled(id string) error {
	// Create a marker file
	id = normalizeModelID(id)
	modelDir := filepath.Join(r.modelsDir, id)
	
	markerPath := filepath.Join(modelDir, ".installed")
	return os.WriteFile(markerPath, []byte{}, 0644)
}

// normalizeModelID normalizes model ID
func normalizeModelID(id string) string {
	return strings.ToLower(strings.TrimSpace(id))
}

// LoadRegistry loads the registry from disk
func (r *Registry) LoadRegistry() error {
	registryPath := filepath.Join(r.modelsDir, "registry.json")
	
	data, err := os.ReadFile(registryPath)
	if err != nil {
		if os.IsNotExist(err) {
			return nil // No registry yet
		}
		return err
	}

	var models map[string]ModelInfo
	if err := json.Unmarshal(data, &models); err != nil {
		return err
	}

	// Merge with built-in models
	for id, info := range models {
		r.models[id] = info
	}

	return nil
}

// SaveRegistry saves the registry to disk
func (r *Registry) SaveRegistry() error {
	if err := os.MkdirAll(r.modelsDir, 0755); err != nil {
		return err
	}

	registryPath := filepath.Join(r.modelsDir, "registry.json")

	data, err := json.MarshalIndent(r.models, "", "  ")
	if err != nil {
		return err
	}

	return os.WriteFile(registryPath, data, 0644)
}

// DownloadModel downloads a model from HuggingFace
func (r *Registry) DownloadModel(modelID string, verbose bool) error {
	info, err := r.GetModelInfo(modelID)
	if err != nil {
		return fmt.Errorf("model '%s' not found: %w", modelID, err)
	}

	// Normalize model ID
	modelID = normalizeModelID(modelID)

	// Determine target directory (use florence2-base as the target)
	targetDir := filepath.Join(r.modelsDir, modelID)

	// For Florence-2 models, use onnx-community repository
	// The task specifies: onnx-community/Florence-2-base
	hfRepo := info.HFRepo
	if info.HFRepo == "microsoft/Florence-2-base" || info.HFRepo == "microsoft/Florence-2-large" {
		// Use ONNX Community repository for Florence-2 models
		hfRepo = "onnx-community/" + filepath.Base(info.HFRepo)
	}

	// Files to download based on the task requirements
	// For Florence-2: config.json, tokenizer.json, tokenizer_config.json, onnx/vision_encoder.onnx, onnx/decoder_model_merged.onnx
	files := []struct {
		path     string
		optional bool
	}{
		{"config.json", false},
		{"tokenizer.json", false},
		{"tokenizer_config.json", false},
		{"onnx/vision_encoder.onnx", false},
		{"onnx/decoder_model_merged.onnx", false},
	}

	// Check if model already exists
	exists := true
	for _, f := range files {
		fullPath := filepath.Join(targetDir, f.path)
		if _, err := os.Stat(fullPath); os.IsNotExist(err) {
			exists = false
			break
		}
	}

	if exists {
		if verbose {
			fmt.Printf("Model '%s' already exists at %s\n", info.Name, targetDir)
		}
		return nil
	}

	// Create model directory
	if err := os.MkdirAll(targetDir, 0755); err != nil {
		return fmt.Errorf("failed to create model directory: %w", err)
	}

	// Create onnx subdirectory
	onnxDir := filepath.Join(targetDir, "onnx")
	if err := os.MkdirAll(onnxDir, 0755); err != nil {
		return fmt.Errorf("failed to create onnx directory: %w", err)
	}

	// Download files from HuggingFace
	baseURL := fmt.Sprintf("https://huggingface.co/%s/resolve/%s/", hfRepo, info.HFRevision)

	for _, f := range files {
		url := baseURL + f.path
		destPath := filepath.Join(targetDir, f.path)

		if verbose {
			fmt.Printf("Downloading %s...\n", f.path)
		}

		if err := downloadFileWithProgress(url, destPath, verbose); err != nil {
			if !f.optional {
				return fmt.Errorf("failed to download %s: %w", f.path, err)
			}
			if verbose {
				fmt.Printf("  Warning: %s download failed (optional)\n", f.path)
			}
		} else if verbose {
			fmt.Printf("  ✓ %s downloaded\n", f.path)
		}
	}

	return nil
}

// downloadFileWithProgress downloads a file with progress bar
func downloadFileWithProgress(url, destPath string, verbose bool) error {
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
