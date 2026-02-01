/**
 * @file model_registry.cpp
 * @brief Model registry implementation
 * 
 * Manages model metadata, local storage, and HuggingFace Hub integration.
 */

#include "model_registry.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <algorithm>

namespace fs = std::filesystem;

namespace vcore {

/* ============================================================================
 * Built-in Model Definitions
 * ============================================================================ */

namespace models {

ModelInfo GetFlorence2Base() {
    ModelInfo info;
    info.id = "florence2-base";
    info.name = "Florence-2 Base";
    info.description = "Microsoft Florence-2 base model for vision-language tasks";
    info.type = VCORE_MODEL_FLORENCE2;
    info.hf_repo = "microsoft/Florence-2-base";
    info.hf_revision = "main";
    info.onnx_file = "model.onnx";
    info.genai_config = "genai_config.json";
    info.tokenizer_file = "tokenizer.json";
    info.memory_required_mb = 1500;  // ~1.5GB for base model
    info.disk_size_mb = 800;
    info.supported_providers = {VCORE_PROVIDER_COREML, VCORE_PROVIDER_CPU};
    info.version = "1.0";
    info.quantization = "fp16";
    return info;
}

ModelInfo GetFlorence2Large() {
    ModelInfo info;
    info.id = "florence2-large";
    info.name = "Florence-2 Large";
    info.description = "Microsoft Florence-2 large model for vision-language tasks";
    info.type = VCORE_MODEL_FLORENCE2;
    info.hf_repo = "microsoft/Florence-2-large";
    info.hf_revision = "main";
    info.onnx_file = "model.onnx";
    info.genai_config = "genai_config.json";
    info.tokenizer_file = "tokenizer.json";
    info.memory_required_mb = 2200;  // ~2.2GB for large model (8GB limit)
    info.disk_size_mb = 1500;
    info.supported_providers = {VCORE_PROVIDER_COREML, VCORE_PROVIDER_CPU};
    info.version = "1.0";
    info.quantization = "fp16";
    return info;
}

ModelInfo GetYOLOv11Nano() {
    ModelInfo info;
    info.id = "yolov11-nano";
    info.name = "YOLOv11 Nano";
    info.description = "Ultralytics YOLOv11 Nano for fast object detection";
    info.type = VCORE_MODEL_YOLOV11;
    info.hf_repo = "ultralytics/yolo11";
    info.hf_revision = "main";
    info.onnx_file = "yolo11n.onnx";
    info.memory_required_mb = 100;
    info.disk_size_mb = 10;
    info.supported_providers = {VCORE_PROVIDER_COREML, VCORE_PROVIDER_CPU};
    info.version = "11.0";
    info.quantization = "fp16";
    return info;
}

ModelInfo GetYOLOv11Small() {
    ModelInfo info;
    info.id = "yolov11-small";
    info.name = "YOLOv11 Small";
    info.description = "Ultralytics YOLOv11 Small for balanced speed/accuracy";
    info.type = VCORE_MODEL_YOLOV11;
    info.hf_repo = "ultralytics/yolo11";
    info.hf_revision = "main";
    info.onnx_file = "yolo11s.onnx";
    info.memory_required_mb = 150;
    info.disk_size_mb = 20;
    info.supported_providers = {VCORE_PROVIDER_COREML, VCORE_PROVIDER_CPU};
    info.version = "11.0";
    info.quantization = "fp16";
    return info;
}

ModelInfo GetMoondream2() {
    ModelInfo info;
    info.id = "moondream2";
    info.name = "Moondream2";
    info.description = "Tiny vision-language model for edge devices";
    info.type = VCORE_MODEL_MOONDREAM2;
    info.hf_repo = "vikhyatk/moondream2";
    info.hf_revision = "main";
    info.onnx_file = "model.onnx";
    info.genai_config = "genai_config.json";
    info.tokenizer_file = "tokenizer.json";
    info.memory_required_mb = 800;  // ~800MB
    info.disk_size_mb = 400;
    info.supported_providers = {VCORE_PROVIDER_COREML, VCORE_PROVIDER_CPU};
    info.version = "2.0";
    info.quantization = "fp16";
    return info;
}

} // namespace models

/* ============================================================================
 * Model Registry Implementation
 * ============================================================================ */

ModelRegistry& ModelRegistry::Instance() {
    static ModelRegistry instance;
    return instance;
}

bool ModelRegistry::Initialize() {
    if (initialized_) {
        return true;
    }

    // Determine models directory
#ifdef __APPLE__
    const char* home = getenv("HOME");
    if (!home) {
        last_error_ = "HOME environment variable not set";
        return false;
    }
    models_dir_ = std::string(home) + "/.vcore/models";
#else
    const char* home = getenv("HOME");
    if (!home) {
        last_error_ = "HOME environment variable not set";
        return false;
    }
    models_dir_ = std::string(home) + "/.vcore/models";
#endif

    // Create directory if needed
    try {
        fs::create_directories(models_dir_);
    } catch (const std::exception& e) {
        last_error_ = std::string("Failed to create models directory: ") + e.what();
        return false;
    }

    registry_file_ = models_dir_ + "/registry.json";

    // Register built-in models
    RegisterBuiltinModels();

    // Load existing registry
    LoadRegistry();

    initialized_ = true;
    return true;
}

void ModelRegistry::RegisterBuiltinModels() {
    auto florence2_base = models::GetFlorence2Base();
    models_[florence2_base.id] = florence2_base;

    auto florence2_large = models::GetFlorence2Large();
    models_[florence2_large.id] = florence2_large;

    auto yolov11_nano = models::GetYOLOv11Nano();
    models_[yolov11_nano.id] = yolov11_nano;

    auto yolov11_small = models::GetYOLOv11Small();
    models_[yolov11_small.id] = yolov11_small;

    auto moondream2 = models::GetMoondream2();
    models_[moondream2.id] = moondream2;
}

bool ModelRegistry::LoadRegistry() {
    if (!fs::exists(registry_file_)) {
        return true;  // No registry yet, that's fine
    }

    try {
        std::ifstream file(registry_file_);
        if (!file.is_open()) {
            return false;
        }

        // TODO: Parse JSON registry
        // For now, just check if file exists
        return true;
    } catch (const std::exception& e) {
        last_error_ = std::string("Failed to load registry: ") + e.what();
        return false;
    }
}

bool ModelRegistry::SaveRegistry() const {
    try {
        std::ofstream file(registry_file_);
        if (!file.is_open()) {
            return false;
        }

        // TODO: Serialize registry to JSON
        file << "{}" << std::endl;
        return true;
    } catch (const std::exception& e) {
        return false;
    }
}

std::string ModelRegistry::GetModelsDirectory() const {
    return models_dir_;
}

std::optional<ModelInfo> ModelRegistry::GetModelInfo(const std::string& model_id) const {
    auto it = models_.find(model_id);
    if (it != models_.end()) {
        return it->second;
    }
    
    // Try aliases
    if (model_id == "florence2" || model_id == "florence-2") {
        return GetModelInfo("florence2-base");
    }
    if (model_id == "yolo" || model_id == "yolov11") {
        return GetModelInfo("yolov11-nano");
    }
    
    return std::nullopt;
}

std::vector<ModelInfo> ModelRegistry::ListAvailableModels() const {
    std::vector<ModelInfo> result;
    for (const auto& [id, info] : models_) {
        result.push_back(info);
    }
    return result;
}

std::vector<ModelInfo> ModelRegistry::ListInstalledModels() const {
    std::vector<ModelInfo> result;
    
    for (const auto& [id, info] : models_) {
        if (IsModelInstalled(id)) {
            result.push_back(info);
        }
    }
    
    return result;
}

bool ModelRegistry::IsModelInstalled(const std::string& model_id) const {
    auto model_path = GetModelPath(model_id);
    if (model_path.empty()) {
        return false;
    }
    
    // Check if model directory exists and has required files
    if (!fs::exists(model_path)) {
        return false;
    }
    
    auto info_opt = GetModelInfo(model_id);
    if (!info_opt.has_value()) {
        return false;
    }
    
    const auto& info = info_opt.value();
    
    // Check for model file
    if (!info.onnx_file.empty()) {
        if (!fs::exists(model_path + "/" + info.onnx_file)) {
            // Try alternative names
            if (!fs::exists(model_path + "/model.onnx") &&
                !fs::exists(model_path + "/encoder_model.onnx")) {
                return false;
            }
        }
    }
    
    return true;
}

std::string ModelRegistry::GetModelPath(const std::string& model_id) const {
    if (models_dir_.empty()) {
        return "";
    }
    
    auto info_opt = GetModelInfo(model_id);
    if (!info_opt.has_value()) {
        return "";
    }
    
    // Map model ID to directory name
    std::string dir_name;
    if (model_id == "florence2" || model_id == "florence-2") {
        dir_name = "florence2-base";
    } else {
        dir_name = model_id;
    }
    
    return models_dir_ + "/" + dir_name;
}

bool ModelRegistry::RegisterModel(const ModelInfo& info) {
    models_[info.id] = info;
    return SaveRegistry();
}

bool ModelRegistry::UnregisterModel(const std::string& model_id) {
    auto it = models_.find(model_id);
    if (it == models_.end()) {
        return false;
    }
    
    models_.erase(it);
    return SaveRegistry();
}

/* ============================================================================
 * C-API Implementation
 * ============================================================================ */

extern "C" {

int vcore_registry_model_count(void) {
    auto& registry = ModelRegistry::Instance();
    if (!registry.IsInitialized()) {
        registry.Initialize();
    }
    
    return static_cast<int>(registry.ListAvailableModels().size());
}

int vcore_registry_get_model(int index, vcore_model_info_c_t* info) {
    if (!info || index < 0) {
        return -1;
    }
    
    auto& registry = ModelRegistry::Instance();
    if (!registry.IsInitialized()) {
        registry.Initialize();
    }
    
    auto models = registry.ListAvailableModels();
    if (index >= static_cast<int>(models.size())) {
        return -1;
    }
    
    const auto& model = models[index];
    
    // Note: These strings are owned by the ModelInfo and will be destroyed
    // when the vector goes out of scope. For a real implementation, we'd
    // need to manage string lifetime properly.
    info->id = model.id.c_str();
    info->name = model.name.c_str();
    info->description = model.description.c_str();
    info->type = model.type;
    info->version = model.version.c_str();
    info->memory_required_mb = model.memory_required_mb;
    info->disk_size_mb = model.disk_size_mb;
    info->is_installed = registry.IsModelInstalled(model.id) ? 1 : 0;
    
    return 0;
}

int vcore_registry_is_model_installed(const char* model_id) {
    if (!model_id) {
        return 0;
    }
    
    auto& registry = ModelRegistry::Instance();
    if (!registry.IsInitialized()) {
        registry.Initialize();
    }
    
    return registry.IsModelInstalled(model_id) ? 1 : 0;
}

int vcore_registry_get_model_path(const char* model_id, char* buffer, size_t buffer_size) {
    if (!model_id || !buffer || buffer_size == 0) {
        return -1;
    }
    
    auto& registry = ModelRegistry::Instance();
    if (!registry.IsInitialized()) {
        registry.Initialize();
    }
    
    std::string path = registry.GetModelPath(model_id);
    if (path.empty()) {
        return -1;
    }
    
    if (path.size() >= buffer_size) {
        return -1;
    }
    
    strncpy(buffer, path.c_str(), buffer_size - 1);
    buffer[buffer_size - 1] = '\0';
    
    return 0;
}

} // extern "C"

} // namespace vcore
