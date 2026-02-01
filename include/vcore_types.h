/**
 * @file vcore_types.h
 * @brief Core type definitions for V-Core inference engine
 * 
 * Defines common types, constants, and structures used across
 * the C-ABI bridge and C++ inference kernel.
 */

#ifndef VCORE_TYPES_H
#define VCORE_TYPES_H

#ifdef __cplusplus
#include <cstdint>
#include <cstddef>
#include <cstring>
#else
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Version Information
 * ============================================================================ */

#define VCORE_VERSION_MAJOR 0
#define VCORE_VERSION_MINOR 1
#define VCORE_VERSION_PATCH 0

/* ============================================================================
 * Error Codes
 * ============================================================================ */

typedef enum {
    VCORE_OK = 0,
    VCORE_ERROR_INVALID_ARGUMENT = -1,
    VCORE_ERROR_OUT_OF_MEMORY = -2,
    VCORE_ERROR_MODEL_NOT_FOUND = -3,
    VCORE_ERROR_MODEL_LOAD_FAILED = -4,
    VCORE_ERROR_INFERENCE_FAILED = -5,
    VCORE_ERROR_INVALID_INPUT = -6,
    VCORE_ERROR_HARDWARE_NOT_AVAILABLE = -7,
    VCORE_ERROR_RECOVERY_REQUIRED = -8,
    VCORE_ERROR_OOM_RISK = -9,
    VCORE_ERROR_UNKNOWN = -99
} vcore_error_t;

/* ============================================================================
 * Hardware Provider Types
 * ============================================================================ */

typedef enum {
    VCORE_PROVIDER_CPU = 0,
    VCORE_PROVIDER_COREML = 1,      // macOS only
    VCORE_PROVIDER_CUDA = 2,        // Linux NVIDIA
    VCORE_PROVIDER_TENSORRT = 3,    // Linux NVIDIA
    VCORE_PROVIDER_OPENVINO = 4,    // Intel/Generic
    VCORE_PROVIDER_METAL = 5        // macOS fallback
} vcore_provider_t;

/* ============================================================================
 * Model Types
 * ============================================================================ */

typedef enum {
    VCORE_MODEL_UNKNOWN = 0,
    VCORE_MODEL_FLORENCE2 = 1,
    VCORE_MODEL_YOLOV11 = 2,
    VCORE_MODEL_MOONDREAM2 = 3,
    VCORE_MODEL_FASTSAM = 4
} vcore_model_type_t;

/* ============================================================================
 * Task Types
 * ============================================================================ */

typedef enum {
    VCORE_TASK_CAPTION = 0,
    VCORE_TASK_DETAILED_CAPTION = 1,
    VCORE_TASK_OCR = 2,
    VCORE_TASK_OBJECT_DETECTION = 3,
    VCORE_TASK_VQA = 4,             // Visual Question Answering
    VCORE_TASK_REGION_PROPOSAL = 5,
    VCORE_TASK_DENSE_REGION_CAPTION = 6
} vcore_task_t;

/* ============================================================================
 * Image Format
 * ============================================================================ */

typedef enum {
    VCORE_FORMAT_RGB = 0,
    VCORE_FORMAT_BGR = 1,
    VCORE_FORMAT_RGBA = 2,
    VCORE_FORMAT_BGRA = 3,
    VCORE_FORMAT_GRAY = 4
} vcore_pixel_format_t;

/* ============================================================================
 * Configuration Structures
 * ============================================================================ */

/**
 * @brief Inference configuration
 */
typedef struct {
    vcore_provider_t provider;      // Hardware execution provider
    vcore_task_t task;              // Task type for VLM
    uint32_t max_tokens;            // Max generation tokens (default: 512)
    float temperature;              // Sampling temperature (default: 0.0 for greedy)
    uint32_t batch_size;            // Batch size (default: 1)
    const char* custom_prompt;      // Optional custom prompt for VQA
} vcore_config_t;

/**
 * @brief Default configuration initializer
 */
#define VCORE_CONFIG_DEFAULT { \
    .provider = VCORE_PROVIDER_COREML, \
    .task = VCORE_TASK_CAPTION, \
    .max_tokens = 512, \
    .temperature = 0.0f, \
    .batch_size = 1, \
    .custom_prompt = nullptr \
}

/**
 * @brief Image buffer descriptor
 * 
 * Zero-copy image buffer for passing decoded frames from Go to C++.
 * The data pointer must remain valid for the duration of the inference call.
 */
typedef struct {
    uint8_t* data;                  // Pixel data pointer (owned by caller)
    int32_t width;                  // Image width in pixels
    int32_t height;                 // Image height in pixels
    int32_t channels;               // Number of channels (1, 3, or 4)
    int32_t stride;                 // Bytes per row (may include padding)
    vcore_pixel_format_t format;    // Pixel format
    int64_t timestamp;              // Frame timestamp (microseconds)
} vcore_image_t;

/**
 * @brief Detection result
 */
typedef struct {
    const char* label;              // Object label
    float box_2d[4];                // [x1, y1, x2, y2] in normalized coords
    float score;                    // Confidence score [0.0, 1.0]
} vcore_detection_t;

/**
 * @brief Inference result
 * 
 * Returned as JSON string from vcore_process_frame.
 * This structure defines the schema for the JSON output.
 */
typedef struct {
    int64_t frame_id;               // Frame identifier
    double latency_ms;              // Inference latency in milliseconds
    vcore_task_t task;              // Task that was performed
    const char* text;               // Generated text (for VLM tasks)
    vcore_detection_t* detections;  // Array of detections (if applicable)
    uint32_t num_detections;        // Number of detections
    vcore_error_t error_code;       // Error code (0 = success)
    const char* error_message;      // Error message (if error_code != 0)
} vcore_result_t;

/* ============================================================================
 * Memory Management
 * ============================================================================ */

/**
 * @brief Memory allocation callback type
 */
typedef void* (*vcore_alloc_fn)(size_t size);

/**
 * @brief Memory deallocation callback type
 */
typedef void (*vcore_free_fn)(void* ptr);

/**
 * @brief Custom allocator configuration
 */
typedef struct {
    vcore_alloc_fn alloc_fn;
    vcore_free_fn free_fn;
} vcore_allocator_t;

/* ============================================================================
 * Constants
 * ============================================================================ */

#define VCORE_MAX_IMAGE_SIZE (4096 * 4096 * 4)  // 64MB max image
#define VCORE_MAX_PATH_LENGTH 4096
#define VCORE_MAX_PROMPT_LENGTH 2048
#define VCORE_MAX_OUTPUT_LENGTH 16384

#ifdef __cplusplus
} // extern "C"
#endif

/* ============================================================================
 * Helper Functions (C++ only)
 * ============================================================================ */

#ifdef __cplusplus
namespace vcore {

/**
 * @brief Convert task enum to string representation
 */
inline const char* vcore_task_to_string(vcore_task_t task) {
    switch (task) {
        case VCORE_TASK_CAPTION: return "caption";
        case VCORE_TASK_DETAILED_CAPTION: return "detailed_caption";
        case VCORE_TASK_OCR: return "ocr";
        case VCORE_TASK_OBJECT_DETECTION: return "object_detection";
        case VCORE_TASK_VQA: return "vqa";
        case VCORE_TASK_REGION_PROPOSAL: return "region_proposal";
        case VCORE_TASK_DENSE_REGION_CAPTION: return "dense_region_caption";
        default: return "unknown";
    }
}

/**
 * @brief Convert string to task enum
 */
inline vcore_task_t vcore_string_to_task(const char* str) {
    if (!str) return VCORE_TASK_CAPTION;
    if (strcmp(str, "caption") == 0) return VCORE_TASK_CAPTION;
    if (strcmp(str, "detailed_caption") == 0) return VCORE_TASK_DETAILED_CAPTION;
    if (strcmp(str, "ocr") == 0) return VCORE_TASK_OCR;
    if (strcmp(str, "object_detection") == 0) return VCORE_TASK_OBJECT_DETECTION;
    if (strcmp(str, "vqa") == 0) return VCORE_TASK_VQA;
    if (strcmp(str, "region_proposal") == 0) return VCORE_TASK_REGION_PROPOSAL;
    if (strcmp(str, "dense_region_caption") == 0) return VCORE_TASK_DENSE_REGION_CAPTION;
    return VCORE_TASK_CAPTION;
}

} // namespace vcore
#endif // __cplusplus

#endif // VCORE_TYPES_H
