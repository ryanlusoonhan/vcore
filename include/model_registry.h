/**
 * @file model_registry.h
 * @brief Model registry for managing downloaded models
 * 
 * Manages model metadata, download URLs, and local storage paths.
 * Integrates with HuggingFace Hub for model downloads.
 */

#ifndef MODEL_REGISTRY_H
#define MODEL_REGISTRY_H

#include "vcore_types.h"
#include <string>
#include <vector>
#include <map>
#include <optional>

namespace vcore {

/* ============================================================================
 * Model Metadata
 * ============================================================================ */

/**
 * @brief Model information structure
 */
struct ModelInfo {
    std::string id;                   // Unique model ID (e.g., "florence2-base")
    std::string name;                 // Human-readable name
    std::string description;          // Model description
    vcore_model_type_t type = VCORE_MODEL_UNKNOWN;
    
    // HuggingFace Hub information
    std::string hf_repo;              // HuggingFace repo ID
    std::string hf_revision;          // Git revision (branch/tag/commit)
    std::vector<std::string> hf_files; // Files to download
    
    // Model specifications
    std::string onnx_file;            // Main ONNX model file
    std::string genai_config;         // GenAI config JSON
    std::string tokenizer_file;       // Tokenizer config
    
    // Memory requirements (MB)
    size_t memory_required_mb = 0;
    size_t disk_size_mb = 0;
    
    // Hardware support
    std::vector<vcore_provider_t> supported_providers;
    
    // Version
    std::string version;
    std::string quantization;         // "fp16", "int8", "int4"
};

/* ============================================================================
 * Model Registry
 * ============================================================================ */

/**
 * @brief Central registry for V-Core models
 * 
 * Manages the built-in model catalog and local model storage.
 * Provides integration with HuggingFace Hub for model downloads.
 */
class ModelRegistry {
public:
    /**
     * @brief Get singleton instance
     */
    static ModelRegistry& Instance();

    /**
     * @brief Initialize the registry
     * 
     * Creates model directory structure if needed.
     * 
     * @return true on success
     */
    bool Initialize();

    /**
     * @brief Check if registry is initialized
     */
    bool IsInitialized() const { return initialized_; }

    /**
     * @brief Get the models directory path
     */
    std::string GetModelsDirectory() const;

    /**
     * @brief Get model info by ID
     * 
     * @param model_id Model identifier (e.g., "florence2", "yolov11")
     * @return ModelInfo if found, nullopt otherwise
     */
    std::optional<ModelInfo> GetModelInfo(const std::string& model_id) const;

    /**
     * @brief List all available models
     */
    std::vector<ModelInfo> ListAvailableModels() const;

    /**
     * @brief List locally installed models
     */
    std::vector<ModelInfo> ListInstalledModels() const;

    /**
     * @brief Check if a model is installed locally
     */
    bool IsModelInstalled(const std::string& model_id) const;

    /**
     * @brief Get path to installed model
     * 
     * @param model_id Model identifier
     * @return Absolute path to model directory, or empty if not installed
     */
    std::string GetModelPath(const std::string& model_id) const;

    /**
     * @brief Register a custom model
     */
    bool RegisterModel(const ModelInfo& info);

    /**
     * @brief Remove a model from registry (does not delete files)
     */
    bool UnregisterModel(const std::string& model_id);

    /**
     * @brief Get the last error message
     */
    const std::string& GetLastError() const { return last_error_; }

private:
    ModelRegistry() = default;
    ~ModelRegistry() = default;

    // Non-copyable
    ModelRegistry(const ModelRegistry&) = delete;
    ModelRegistry& operator=(const ModelRegistry&) = delete;

    /**
     * @brief Register built-in models
     */
    void RegisterBuiltinModels();

    /**
     * @brief Load registry from disk
     */
    bool LoadRegistry();

    /**
     * @brief Save registry to disk
     */
    bool SaveRegistry() const;

private:
    bool initialized_ = false;
    std::string models_dir_;
    std::string registry_file_;
    std::map<std::string, ModelInfo> models_;
    std::string last_error_;
};

/* ============================================================================
 * Built-in Model Definitions
 * ============================================================================ */

namespace models {

/**
 * @brief Get Florence-2 model info
 */
ModelInfo GetFlorence2Base();
ModelInfo GetFlorence2Large();

/**
 * @brief Get YOLOv11 model info
 */
ModelInfo GetYOLOv11Nano();
ModelInfo GetYOLOv11Small();

/**
 * @brief Get Moondream2 model info
 */
ModelInfo GetMoondream2();

} // namespace models

/* ============================================================================
 * C-API for Go Bridge
 * ============================================================================ */

extern "C" {

/**
 * @brief C-compatible model info structure
 */
typedef struct {
    const char* id;
    const char* name;
    const char* description;
    vcore_model_type_t type;
    const char* version;
    size_t memory_required_mb;
    size_t disk_size_mb;
    int is_installed;
} vcore_model_info_c_t;

/**
 * @brief Get number of available models
 */
int vcore_registry_model_count(void);

/**
 * @brief Get model info by index
 * 
 * @param index Model index (0 to count-1)
 * @param info Output structure to fill
 * @return 0 on success, -1 on error
 */
int vcore_registry_get_model(int index, vcore_model_info_c_t* info);

/**
 * @brief Check if model is installed
 */
int vcore_registry_is_model_installed(const char* model_id);

/**
 * @brief Get model installation path
 * 
 * @param model_id Model ID
 * @param buffer Buffer to store path
 * @param buffer_size Buffer size
 * @return 0 on success, -1 on error
 */
int vcore_registry_get_model_path(const char* model_id, char* buffer, size_t buffer_size);

} // extern "C"

} // namespace vcore

#endif // MODEL_REGISTRY_H
