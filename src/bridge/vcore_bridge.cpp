/**
 * @file vcore_bridge.cpp
 * @brief C-ABI Bridge implementation for Go-to-C++ communication
 * 
 * Implements the handle-based object management pattern to allow Go
 * to safely interact with C++ inference engine instances.
 */

#include "vcore_bridge.h"
#include "vlm_engine.h"
#include "model_registry.h"
#include "json_utils.h"
#include "image_utils.h"

#include <unordered_map>
#include <mutex>
#include <memory>
#include <cstring>
#include <cstdio>
#include <iostream>

// Platform-specific includes
#ifdef __APPLE__
#include <TargetConditionals.h>
#include <sys/sysctl.h>
#endif

namespace {

/* ============================================================================
 * Handle Management
 * ============================================================================ */

class HandleManager {
public:
    static HandleManager& Instance() {
        static HandleManager instance;
        return instance;
    }

    vcore_engine_handle_t Create(std::unique_ptr<vcore::VLMEngine> engine) {
        std::lock_guard<std::mutex> lock(mutex_);
        vcore_engine_handle_t handle = next_handle_++;
        engines_[handle] = std::move(engine);
        return handle;
    }

    vcore::VLMEngine* Get(vcore_engine_handle_t handle) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = engines_.find(handle);
        if (it != engines_.end()) {
            return it->second.get();
        }
        return nullptr;
    }

    void Destroy(vcore_engine_handle_t handle) {
        std::lock_guard<std::mutex> lock(mutex_);
        engines_.erase(handle);
    }

    void SetLastError(vcore_engine_handle_t handle, const std::string& error) {
        std::lock_guard<std::mutex> lock(mutex_);
        last_errors_[handle] = error;
    }

    std::string GetLastError(vcore_engine_handle_t handle) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = last_errors_.find(handle);
        if (it != last_errors_.end()) {
            return it->second;
        }
        return "";
    }

private:
    HandleManager() : next_handle_(1) {}
    ~HandleManager() = default;

    std::mutex mutex_;
    vcore_engine_handle_t next_handle_;
    std::unordered_map<vcore_engine_handle_t, std::unique_ptr<vcore::VLMEngine>> engines_;
    std::unordered_map<vcore_engine_handle_t, std::string> last_errors_;
};

/* ============================================================================
 * Thread-local Error Storage
 * ============================================================================ */

thread_local std::string g_last_error;

} // anonymous namespace

/* ============================================================================
 * C-API Implementation
 * ============================================================================ */

extern "C" {

vcore_engine_handle_t vcore_engine_create(
    const char* model_path,
    const vcore_config_t* config
) {
    if (!model_path || !config) {
        g_last_error = "Invalid arguments: model_path and config required";
        return VCORE_INVALID_HANDLE;
    }

    vcore::VLMEngine::Config engine_config;
    engine_config.model_path = model_path;
    engine_config.provider = config->provider;
    engine_config.max_tokens = config->max_tokens > 0 ? config->max_tokens : 512;
    engine_config.temperature = config->temperature;

    // Memory safety for 8GB devices
    if (engine_config.max_tokens > 512) {
        engine_config.max_tokens = 512;  // Cap for memory safety
    }

    auto engine = vcore::VLMEngine::Create(engine_config);
    if (!engine || !engine->IsInitialized()) {
        g_last_error = engine ? engine->GetLastError() : "Failed to create engine";
        return VCORE_INVALID_HANDLE;
    }

    return HandleManager::Instance().Create(std::move(engine));
}

void vcore_engine_destroy(vcore_engine_handle_t handle) {
    if (handle != VCORE_INVALID_HANDLE) {
        HandleManager::Instance().Destroy(handle);
    }
}

const char* vcore_engine_get_last_error(vcore_engine_handle_t handle) {
    static thread_local std::string error_buffer;
    
    if (handle == VCORE_INVALID_HANDLE) {
        error_buffer = g_last_error;
    } else {
        error_buffer = HandleManager::Instance().GetLastError(handle);
    }
    
    return error_buffer.empty() ? nullptr : error_buffer.c_str();
}

const char* vcore_process_image(
    vcore_engine_handle_t handle,
    const vcore_image_t* image,
    const char* prompt
) {
    if (handle == VCORE_INVALID_HANDLE || !image) {
        g_last_error = "Invalid handle or image";
        return nullptr;
    }

    auto* engine = HandleManager::Instance().Get(handle);
    if (!engine) {
        g_last_error = "Engine not found";
        return nullptr;
    }

    // Validate image
    if (!vcore::ValidateImageBuffer(image)) {
        HandleManager::Instance().SetLastError(handle, "Invalid image buffer");
        return vcore::AllocateCString(vcore::SerializeError(
            VCORE_ERROR_INVALID_INPUT, "Invalid image buffer"
        ));
    }

    // Run inference
    auto result = engine->RunInference(*image, VCORE_TASK_CAPTION, prompt);
    
    if (result.error != VCORE_OK) {
        HandleManager::Instance().SetLastError(handle, result.error_message);
    }

    // Convert to VLMResult for serialization
    vcore::VLMResult vlm_result;
    vlm_result.latency_ms = result.latency_ms;
    vlm_result.text = result.text;
    vlm_result.error = result.error;
    vlm_result.error_message = result.error_message;
    vlm_result.tokens_generated = result.tokens_generated;
    vlm_result.tokens_per_second = result.tokens_per_second;

    std::string json = vcore::SerializeVLMResult(vlm_result);
    return vcore::AllocateCString(json);
}

const char* vcore_process_image_file(
    vcore_engine_handle_t handle,
    const char* image_path,
    const char* prompt
) {
    if (handle == VCORE_INVALID_HANDLE || !image_path) {
        g_last_error = "Invalid handle or image path";
        return nullptr;
    }

    // Load image
    int width, height;
    auto image_data = vcore::LoadImageFromFile(image_path, &width, &height, 3);
    
    if (image_data.empty()) {
        std::string error = "Failed to load image: " + std::string(image_path);
        HandleManager::Instance().SetLastError(handle, error);
        return vcore::AllocateCString(vcore::SerializeError(
            VCORE_ERROR_INVALID_INPUT, error
        ));
    }

    // Create image descriptor
    vcore_image_t image;
    image.data = image_data.data();
    image.width = width;
    image.height = height;
    image.channels = 3;
    image.stride = width * 3;
    image.format = VCORE_FORMAT_RGB;
    image.timestamp = 0;

    // Process
    return vcore_process_image(handle, &image, prompt);
}

void vcore_free_string(const char* str) {
    vcore::FreeCString(str);
}

const char* vcore_get_version(void) {
    static const char* version = "0.1.0";
    return version;
}

int vcore_is_provider_available(vcore_provider_t provider) {
#ifdef __APPLE__
    switch (provider) {
        case VCORE_PROVIDER_CPU:
            return 1;
        case VCORE_PROVIDER_COREML:
            // Check if running on Apple Silicon
            #if TARGET_OS_MAC && TARGET_CPU_ARM64
            return 1;
            #else
            return 0;
            #endif
        case VCORE_PROVIDER_METAL:
            return 1;  // Metal is always available on macOS
        default:
            return 0;
    }
#else
    switch (provider) {
        case VCORE_PROVIDER_CPU:
            return 1;
        default:
            return 0;
    }
#endif
}

vcore_provider_t vcore_get_recommended_provider(void) {
#ifdef __APPLE__
    #if TARGET_CPU_ARM64
    return VCORE_PROVIDER_COREML;  // CoreML on Apple Silicon
    #else
    return VCORE_PROVIDER_CPU;     // CPU on Intel Mac
    #endif
#else
    return VCORE_PROVIDER_CPU;
#endif
}

const char* vcore_provider_to_string(vcore_provider_t provider) {
    switch (provider) {
        case VCORE_PROVIDER_CPU: return "CPU";
        case VCORE_PROVIDER_COREML: return "CoreML";
        case VCORE_PROVIDER_CUDA: return "CUDA";
        case VCORE_PROVIDER_TENSORRT: return "TensorRT";
        case VCORE_PROVIDER_OPENVINO: return "OpenVINO";
        case VCORE_PROVIDER_METAL: return "Metal";
        default: return "Unknown";
    }
}

const char* vcore_task_to_string(vcore_task_t task) {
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

vcore_error_t vcore_get_models_directory(char* buffer, size_t buffer_size) {
    if (!buffer || buffer_size == 0) {
        return VCORE_ERROR_INVALID_ARGUMENT;
    }

#ifdef __APPLE__
    const char* home = getenv("HOME");
    if (!home) {
        return VCORE_ERROR_UNKNOWN;
    }
    std::string path = std::string(home) + "/.vcore/models";
#else
    const char* home = getenv("HOME");
    if (!home) {
        return VCORE_ERROR_UNKNOWN;
    }
    std::string path = std::string(home) + "/.vcore/models";
#endif

    if (path.size() >= buffer_size) {
        return VCORE_ERROR_INVALID_ARGUMENT;
    }

    strncpy(buffer, path.c_str(), buffer_size - 1);
    buffer[buffer_size - 1] = '\0';

    return VCORE_OK;
}

vcore_error_t vcore_registry_init(void) {
    try {
        auto& registry = vcore::ModelRegistry::Instance();
        if (!registry.Initialize()) {
            return VCORE_ERROR_UNKNOWN;
        }
        return VCORE_OK;
    } catch (const std::exception& e) {
        fprintf(stderr, "[vcore] Registry init exception: %s\n", e.what());
        fflush(stderr);
        return VCORE_ERROR_UNKNOWN;
    } catch (...) {
        fprintf(stderr, "[vcore] Registry init unknown exception\n");
        fflush(stderr);
        return VCORE_ERROR_UNKNOWN;
    }
}

} // extern "C"
