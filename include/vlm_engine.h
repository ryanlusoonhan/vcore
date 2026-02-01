/**
 * @file vlm_engine.h
 * @brief Vision-Language Model inference engine using onnxruntime-genai
 *
 * Implements the Florence-2 and other VLM inference pipeline with
 * KV-caching support for efficient auto-regressive text generation.
 */

#ifndef VLM_ENGINE_H
#define VLM_ENGINE_H

#include "ort_genai.h"
#include "vcore_types.h"
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace onnxruntime {
namespace genai {
// Type aliases for convenience
using OgaModelPtr = std::unique_ptr<OgaModel>;
using OgaTokenizerPtr = std::unique_ptr<OgaTokenizer>;
using OgaMultiModalProcessorPtr = std::unique_ptr<OgaMultiModalProcessor>;
using OgaGeneratorPtr = std::unique_ptr<OgaGenerator>;
} // namespace genai
} // namespace onnxruntime

namespace vcore {

/* ============================================================================
 * Forward Declarations
 * ============================================================================
 */

class VLMEngine;
using VLMEnginePtr = std::unique_ptr<VLMEngine>;

/* ============================================================================
 * VLM Engine Class
 * ============================================================================
 */

/**
 * @brief Vision-Language Model inference engine
 *
 * Wraps onnxruntime-genai to provide Florence-2 and similar VLM inference.
 * Features:
 * - KV-caching for efficient generation
 * - CoreML/Metal execution provider support
 * - Memory-bounded generation (max_tokens)
 * - Zero-copy image preprocessing
 */
class VLMEngine {
public:
  /**
   * @brief Configuration for VLM engine
   */
  struct Config {
    std::string model_path; // Path to ONNX model
    vcore_provider_t provider = VCORE_PROVIDER_COREML;
    uint32_t max_tokens = 512; // Memory safety cap
    float temperature = 0.0f;  // 0.0 = greedy
    uint32_t top_k = 1;        // Greedy by default
    float top_p = 1.0f;
    bool use_kv_cache = true; // Enable KV-caching

    // Memory constraints for 8GB devices
    size_t max_memory_mb = 2048;      // 2GB cap
    bool enable_memory_arena = false; // Disable for memory frugality
  };

  /**
   * @brief Generation result
   */
  struct Result {
    std::string text;               // Generated text
    double latency_ms = 0.0;        // Total latency
    uint32_t tokens_generated = 0;  // Number of tokens
    double tokens_per_second = 0.0; // Throughput
    vcore_error_t error = VCORE_OK;
    std::string error_message;
  };

  /**
   * @brief Task prompt templates for Florence-2
   */
  struct TaskPrompt {
    static const char *Caption;
    static const char *DetailedCaption;
    static const char *MoreDetailedCaption;
    static const char *OCR;
    static const char *OCRWithRegion;
    static const char *ObjectDetection;
    static const char *DenseRegionCaption;
    static const char *RegionProposal;

    // Returns prompt for task, optionally with text input
    static std::string GetPrompt(vcore_task_t task,
                                 const char *custom_text = nullptr);
  };

public:
  /**
   * @brief Create a new VLM engine
   *
   * @param config Engine configuration
   * @return Unique pointer to engine, or nullptr on error
   */
  static VLMEnginePtr Create(const Config &config);

  /**
   * @brief Destructor
   */
  ~VLMEngine();

  // Non-copyable, non-movable (contains opaque handles)
  VLMEngine(const VLMEngine &) = delete;
  VLMEngine &operator=(const VLMEngine &) = delete;
  VLMEngine(VLMEngine &&) = delete;
  VLMEngine &operator=(VLMEngine &&) = delete;

  /**
   * @brief Check if engine is initialized and ready
   */
  bool IsInitialized() const { return initialized_; }

  /**
   * @brief Get the last error message
   */
  const std::string &GetLastError() const { return last_error_; }

  /**
   * @brief Run inference on an image
   *
   * @param image Image buffer (must be RGB, 3 channels)
   * @param task Task to perform
   * @param custom_prompt Optional custom prompt text
   * @return Generation result
   */
  Result RunInference(const vcore_image_t &image,
                      vcore_task_t task = VCORE_TASK_CAPTION,
                      const char *custom_prompt = nullptr);

  /**
   * @brief Run inference with raw prompt
   *
   * @param image Image buffer
   * @param prompt_text Full prompt text
   * @return Generation result
   */
  Result RunInferenceWithPrompt(const vcore_image_t &image,
                                const std::string &prompt_text);

  /**
   * @brief Get model information
   */
  std::string GetModelInfo() const;

  /**
   * @brief Get memory usage statistics
   */
  struct MemoryStats {
    size_t current_mb = 0;
    size_t peak_mb = 0;
    size_t kv_cache_mb = 0;
  };
  MemoryStats GetMemoryStats() const;

private:
  VLMEngine() = default;

  /**
   * @brief Initialize the engine
   */
  bool Initialize(const Config &config);

  /**
   * @brief Preprocess image for vision encoder
   */
  bool PreprocessImage(const vcore_image_t &image,
                       std::vector<float> &output_buffer, int target_width,
                       int target_height);

  /**
   * @brief Run the generation loop
   */
  Result Generate(const std::vector<float> &image_embeddings,
                  const std::string &prompt);

  /**
   * @brief Apply CoreML provider settings
   */
  void ConfigureCoreMLProvider(void *session_options);

private:
  // High-level GenAI objects
  onnxruntime::genai::OgaModelPtr model_;
  onnxruntime::genai::OgaTokenizerPtr tokenizer_;
  onnxruntime::genai::OgaMultiModalProcessorPtr processor_;

  // Generation state
  Config config_;
  bool initialized_ = false;
  std::string last_error_;

  // Memory tracking
  mutable size_t peak_memory_mb_ = 0;

  // Model metadata
  int image_size_ = 768;
  int vocab_size_ = 51289;
};

/* ============================================================================
 * Helper Functions
 * ============================================================================
 */

/**
 * @brief Convert vcore_task_t to Florence-2 task prompt
 */
std::string TaskToFlorence2Prompt(vcore_task_t task,
                                  const char *custom_text = nullptr);

/**
 * @brief Parse Florence-2 output (handles special tokens)
 */
std::string ParseFlorence2Output(const std::string &raw_output);

} // namespace vcore

#endif // VLM_ENGINE_H
