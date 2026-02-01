/**
 * @file vcore_bridge.h
 * @brief C-ABI Bridge for Go-to-C++ communication
 * 
 * This header defines the C-compatible interface that allows Go code
 * to interact with the C++ inference kernel via CGO.
 * 
 * Design Pattern: Handle-based opaque object management
 * - Go holds a handle (int32_t) to C++ objects
 * - C++ manages object lifetime and memory
 * - Zero-copy buffer sharing for image data
 */

#ifndef VCORE_BRIDGE_H
#define VCORE_BRIDGE_H

#include "vcore_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Engine Lifecycle
 * ============================================================================ */

/**
 * @brief Opaque handle to inference engine instance
 */
typedef int32_t vcore_engine_handle_t;

#define VCORE_INVALID_HANDLE 0

/**
 * @brief Create a new inference engine instance
 * 
 * @param model_path Path to the ONNX model directory
 * @param config Inference configuration
 * @return Engine handle (>0) on success, VCORE_INVALID_HANDLE on error
 */
vcore_engine_handle_t vcore_engine_create(
    const char* model_path,
    const vcore_config_t* config
);

/**
 * @brief Destroy an inference engine instance
 * 
 * @param handle Engine handle returned by vcore_engine_create
 */
void vcore_engine_destroy(vcore_engine_handle_t handle);

/**
 * @brief Get the last error message
 * 
 * @param handle Engine handle
 * @return Error message string (valid until next call on same handle)
 */
const char* vcore_engine_get_last_error(vcore_engine_handle_t handle);

/* ============================================================================
 * Single Image Inference
 * ============================================================================ */

/**
 * @brief Process a single image and return results as JSON
 * 
 * This is the primary interface for single-image VLM inference.
 * The returned JSON string must be freed by the caller using vcore_free_string.
 * 
 * @param handle Engine handle
 * @param image Image buffer descriptor (data must remain valid during call)
 * @param prompt Optional prompt for VQA tasks (can be NULL)
 * @return JSON string with inference results, or NULL on error
 * 
 * Example output:
 * {
 *   "frame_id": 1,
 *   "latency_ms": 245.3,
 *   "task": "caption",
 *   "text": "A person sitting at a desk with a laptop",
 *   "detections": [],
 *   "error_code": 0
 * }
 */
const char* vcore_process_image(
    vcore_engine_handle_t handle,
    const vcore_image_t* image,
    const char* prompt
);

/**
 * @brief Process image from file path
 * 
 * Convenience function that loads and processes an image file.
 * 
 * @param handle Engine handle
 * @param image_path Path to image file (PNG, JPEG, etc.)
 * @param prompt Optional prompt for VQA tasks
 * @return JSON string with inference results, or NULL on error
 */
const char* vcore_process_image_file(
    vcore_engine_handle_t handle,
    const char* image_path,
    const char* prompt
);

/* ============================================================================
 * String Memory Management
 * ============================================================================ */

/**
 * @brief Free a string returned by the bridge
 * 
 * Must be called on all string return values to prevent memory leaks.
 * 
 * @param str String to free
 */
void vcore_free_string(const char* str);

/* ============================================================================
 * Utility Functions
 * ============================================================================ */

/**
 * @brief Get V-Core version string
 * 
 * @return Version string (e.g., "0.1.0")
 */
const char* vcore_get_version(void);

/**
 * @brief Check if a hardware provider is available
 * 
 * @param provider Provider to check
 * @return 1 if available, 0 if not
 */
int vcore_is_provider_available(vcore_provider_t provider);

/**
 * @brief Get the recommended provider for the current platform
 * 
 * @return Recommended provider based on available hardware
 */
vcore_provider_t vcore_get_recommended_provider(void);

/**
 * @brief Get provider name as string
 * 
 * @param provider Provider enum value
 * @return Human-readable provider name
 */
const char* vcore_provider_to_string(vcore_provider_t provider);

/**
 * @brief Get task name as string
 * 
 * @param task Task enum value
 * @return Human-readable task name
 */
const char* vcore_task_to_string(vcore_task_t task);

/* ============================================================================
 * Model Registry
 * ============================================================================ */

/**
 * @brief Get default model directory path
 * 
 * Returns the platform-specific path where models are stored.
 * 
 * @param buffer Buffer to store path
 * @param buffer_size Size of buffer
 * @return VCORE_OK on success, error code on failure
 */
vcore_error_t vcore_get_models_directory(char* buffer, size_t buffer_size);

/**
 * @brief Initialize the model registry
 * 
 * Creates the models directory if it doesn't exist.
 * 
 * @return VCORE_OK on success, error code on failure
 */
vcore_error_t vcore_registry_init(void);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // VCORE_BRIDGE_H
