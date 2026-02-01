/**
 * @file bridge.go
 * @brief CGO bridge to C++ inference engine
 *
 * Implements the Go-to-C++ communication using CGO and the C-ABI.
 */

package inference

/*
#cgo LDFLAGS: ${SRCDIR}/../../build/libvcore.a -lc++ -framework Foundation -framework Accelerate -framework CoreML -framework Metal
#cgo CFLAGS: -I${SRCDIR}/../../include

#include <stdlib.h>
#include "vcore_bridge.h"
*/
import "C"

import (
	"fmt"
	"runtime"
	"unsafe"
)

// Provider represents the hardware execution provider
type Provider int

const (
	ProviderCPU Provider = iota
	ProviderCoreML
	ProviderCUDA
	ProviderTensorRT
	ProviderOpenVINO
	ProviderMetal
	ProviderAuto // Auto-detect best provider
)

// Task represents the inference task type
type Task int

const (
	TaskCaption Task = iota
	TaskDetailedCaption
	TaskOCR
	TaskObjectDetection
	TaskVQA
	TaskRegionProposal
	TaskDenseRegionCaption
)

// EngineConfig contains engine configuration
type EngineConfig struct {
	ModelPath   string
	Provider    Provider
	Task        string
	MaxTokens   int
	Temperature float64
}

// Result contains inference results
type Result struct {
	FrameID         int64
	LatencyMs       float64
	Task            string
	Text            string
	Detections      []Detection
	ErrorCode       int
	ErrorMessage    string
	TokensGenerated int
	TokensPerSecond float64
	JSON            string
}

// Detection represents an object detection
type Detection struct {
	Label string
	Box2D [4]float64
	Score float64
}

// Engine represents the inference engine
type Engine struct {
	handle C.vcore_engine_handle_t
	config EngineConfig
}

// Initialize initializes the inference subsystem
func Initialize() {
	C.vcore_registry_init()
}

// NewEngine creates a new inference engine
func NewEngine(config EngineConfig) (*Engine, error) {
	cModelPath := C.CString(config.ModelPath)
	defer C.free(unsafe.Pointer(cModelPath))

	// Map provider
	var cProvider C.vcore_provider_t
	switch config.Provider {
	case ProviderCoreML:
		cProvider = C.VCORE_PROVIDER_COREML
	case ProviderMetal:
		cProvider = C.VCORE_PROVIDER_METAL
	case ProviderCPU:
		cProvider = C.VCORE_PROVIDER_CPU
	default:
		cProvider = C.VCORE_PROVIDER_COREML
	}

	// Map task
	var cTask C.vcore_task_t
	switch config.Task {
	case "caption":
		cTask = C.VCORE_TASK_CAPTION
	case "detailed_caption":
		cTask = C.VCORE_TASK_DETAILED_CAPTION
	case "ocr":
		cTask = C.VCORE_TASK_OCR
	case "object_detection":
		cTask = C.VCORE_TASK_OBJECT_DETECTION
	case "vqa":
		cTask = C.VCORE_TASK_VQA
	default:
		cTask = C.VCORE_TASK_CAPTION
	}

	// Create config
	cConfig := C.vcore_config_t{
		provider:   cProvider,
		task:       cTask,
		max_tokens: C.uint32_t(config.MaxTokens),
		temperature: C.float(config.Temperature),
	}

	handle := C.vcore_engine_create(cModelPath, &cConfig)
	if handle == C.VCORE_INVALID_HANDLE {
		return nil, fmt.Errorf("failed to create engine")
	}

	engine := &Engine{
		handle: handle,
		config: config,
	}

	// Set finalizer to ensure cleanup
	runtime.SetFinalizer(engine, (*Engine).Close)

	return engine, nil
}

// Close destroys the engine
func (e *Engine) Close() {
	if e.handle != C.VCORE_INVALID_HANDLE {
		C.vcore_engine_destroy(e.handle)
		e.handle = C.VCORE_INVALID_HANDLE
	}
}

// ProcessImage runs inference on an image file
func (e *Engine) ProcessImage(imagePath, prompt string) (Result, error) {
	cImagePath := C.CString(imagePath)
	defer C.free(unsafe.Pointer(cImagePath))

	var cPrompt *C.char
	if prompt != "" {
		cPrompt = C.CString(prompt)
		defer C.free(unsafe.Pointer(cPrompt))
	}

	cResult := C.vcore_process_image_file(e.handle, cImagePath, cPrompt)
	if cResult == nil {
		return Result{}, fmt.Errorf("inference failed")
	}
	defer C.vcore_free_string(cResult)

	resultStr := C.GoString(cResult)

	// Parse JSON result
	return parseResult(resultStr), nil
}

// parseResult parses the JSON result string
func parseResult(jsonStr string) Result {
	// For now, return a simple result
	// In production, use encoding/json to parse
	return Result{
		JSON: jsonStr,
	}
}

// GetRecommendedProvider returns the recommended provider for the platform
func GetRecommendedProvider() Provider {
	provider := C.vcore_get_recommended_provider()
	switch provider {
	case C.VCORE_PROVIDER_COREML:
		return ProviderCoreML
	case C.VCORE_PROVIDER_METAL:
		return ProviderMetal
	case C.VCORE_PROVIDER_CPU:
		return ProviderCPU
	default:
		return ProviderCPU
	}
}

// IsProviderAvailable checks if a provider is available
func IsProviderAvailable(provider Provider) bool {
	var cProvider C.vcore_provider_t
	switch provider {
	case ProviderCoreML:
		cProvider = C.VCORE_PROVIDER_COREML
	case ProviderMetal:
		cProvider = C.VCORE_PROVIDER_METAL
	case ProviderCPU:
		cProvider = C.VCORE_PROVIDER_CPU
	default:
		return false
	}
	return C.vcore_is_provider_available(cProvider) != 0
}

// ProviderToString converts provider to string
func ProviderToString(provider Provider) string {
	var cProvider C.vcore_provider_t
	switch provider {
	case ProviderCoreML:
		cProvider = C.VCORE_PROVIDER_COREML
	case ProviderMetal:
		cProvider = C.VCORE_PROVIDER_METAL
	case ProviderCPU:
		cProvider = C.VCORE_PROVIDER_CPU
	default:
		return "unknown"
	}
	return C.GoString(C.vcore_provider_to_string(cProvider))
}

// ProviderFromString converts string to provider
func ProviderFromString(s string) Provider {
	switch s {
	case "coreml":
		return ProviderCoreML
	case "metal":
		return ProviderMetal
	case "cpu":
		return ProviderCPU
	case "auto", "":
		return ProviderAuto
	default:
		return ProviderAuto
	}
}

// GetPlatformInfo returns platform information
func GetPlatformInfo() string {
	return fmt.Sprintf("%s/%s", runtime.GOOS, runtime.GOARCH)
}
