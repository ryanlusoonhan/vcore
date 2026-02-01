/**
 * @file json_utils.h
 * @brief JSON serialization utilities for inference results
 * 
 * Provides standardized JSON output formatting for all V-Core
 * inference results according to the specification.
 */

#ifndef JSON_UTILS_H
#define JSON_UTILS_H

#include "vcore_types.h"
#include <string>
#include <vector>
#include <sstream>

namespace vcore {

/* ============================================================================
 * JSON Builder
 * ============================================================================ */

/**
 * @brief Simple JSON builder for inference results
 * 
 * Creates standardized JSON output without external dependencies.
 */
class JSONBuilder {
public:
    JSONBuilder();
    ~JSONBuilder() = default;

    // Non-copyable
    JSONBuilder(const JSONBuilder&) = delete;
    JSONBuilder& operator=(const JSONBuilder&) = delete;

    // Movable
    JSONBuilder(JSONBuilder&&) = default;
    JSONBuilder& operator=(JSONBuilder&&) = default;

    /**
     * @brief Add integer field
     */
    JSONBuilder& Add(const std::string& key, int64_t value);

    /**
     * @brief Add double field
     */
    JSONBuilder& Add(const std::string& key, double value);

    /**
     * @brief Add string field
     */
    JSONBuilder& Add(const std::string& key, const std::string& value);

    /**
     * @brief Add string field (raw pointer)
     */
    JSONBuilder& Add(const std::string& key, const char* value);

    /**
     * @brief Add boolean field
     */
    JSONBuilder& Add(const std::string& key, bool value);

    /**
     * @brief Add null field
     */
    JSONBuilder& AddNull(const std::string& key);

    /**
     * @brief Start array
     */
    JSONBuilder& StartArray(const std::string& key);

    /**
     * @brief End array
     */
    JSONBuilder& EndArray();

    /**
     * @brief Start object
     */
    JSONBuilder& StartObject(const std::string& key);

    /**
     * @brief Start object (inline, no key)
     */
    JSONBuilder& StartObject();

    /**
     * @brief End object
     */
    JSONBuilder& EndObject();

    /**
     * @brief Add detection to array
     */
    JSONBuilder& AddDetection(const vcore_detection_t& detection);

    /**
     * @brief Get the JSON string
     */
    std::string ToString() const;

    /**
     * @brief Clear the builder
     */
    void Clear();

private:
    void EscapeString(const std::string& input, std::ostream& output);
    void AddCommaIfNeeded();

private:
    std::ostringstream stream_;
    std::vector<char> container_stack_;  // '{' for object, '[' for array
    bool needs_comma_ = false;
};

/* ============================================================================
 * Result Serialization
 * ============================================================================ */

/**
 * @brief Serialize inference result to JSON
 * 
 * Standard output format:
 * {
 *   "frame_id": 1,
 *   "latency_ms": 245.3,
 *   "task": "caption",
 *   "text": "A person sitting at a desk",
 *   "detections": [
 *     {"label": "person", "box_2d": [0.1, 0.2, 0.5, 0.8], "score": 0.95}
 *   ],
 *   "error_code": 0,
 *   "error_message": null
 * }
 */
std::string SerializeResult(const vcore_result_t& result);

/**
 * @brief Serialize VLM result to JSON
 */
struct VLMResult {
    int64_t frame_id = 0;
    double latency_ms = 0.0;
    vcore_task_t task = VCORE_TASK_CAPTION;
    std::string text;
    vcore_error_t error = VCORE_OK;
    std::string error_message;
    uint32_t tokens_generated = 0;
    double tokens_per_second = 0.0;
};

std::string SerializeVLMResult(const VLMResult& result);

/**
 * @brief Serialize detection result to JSON
 */
struct DetectionResult {
    int64_t frame_id = 0;
    double latency_ms = 0.0;
    std::vector<vcore_detection_t> detections;
    vcore_error_t error = VCORE_OK;
    std::string error_message;
};

std::string SerializeDetectionResult(const DetectionResult& result);

/**
 * @brief Serialize error result to JSON
 */
std::string SerializeError(
    vcore_error_t error_code,
    const std::string& error_message,
    int64_t frame_id = 0
);

/* ============================================================================
 * C-API String Management
 * ============================================================================ */

/**
 * @brief Allocate a C string from std::string
 * 
 * The returned string must be freed with vcore_free_string.
 * 
 * @param str Source string
 * @return Newly allocated C string
 */
char* AllocateCString(const std::string& str);

/**
 * @brief Free a C string
 */
void FreeCString(const char* str);

} // namespace vcore

/* ============================================================================
 * C-API
 * ============================================================================ */

extern "C" {

/**
 * @brief Serialize result to JSON string
 * 
 * @param result Result structure
 * @return Newly allocated JSON string (caller must free with vcore_free_string)
 */
char* vcore_json_serialize_result(const vcore_result_t* result);

/**
 * @brief Create error JSON
 */
char* vcore_json_create_error(vcore_error_t error_code, const char* message);

} // extern "C"

#endif // JSON_UTILS_H
