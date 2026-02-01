#include "vlm_engine.h"
#include "image_utils.h"
#include "onnxruntime-genai/src/models/onnxruntime_api.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <span>
#include <sstream>
#include <vector>

namespace vcore {

/* ============================================================================
 * Task Prompt Definitions (Florence-2)
 * ============================================================================
 */

const char *VLMEngine::TaskPrompt::Caption = "<CAPTION>";
const char *VLMEngine::TaskPrompt::DetailedCaption = "<DETAILED_CAPTION>";
const char *VLMEngine::TaskPrompt::MoreDetailedCaption =
    "<MORE_DETAILED_CAPTION>";
const char *VLMEngine::TaskPrompt::OCR = "<OCR>";
const char *VLMEngine::TaskPrompt::OCRWithRegion = "<OCR_WITH_REGION>";
const char *VLMEngine::TaskPrompt::ObjectDetection = "<OD>";
const char *VLMEngine::TaskPrompt::DenseRegionCaption =
    "<DENSE_REGION_CAPTION>";
const char *VLMEngine::TaskPrompt::RegionProposal = "<REGION_PROPOSAL>";

std::string VLMEngine::TaskPrompt::GetPrompt(vcore_task_t task,
                                             const char *custom_text) {
  switch (task) {
  case VCORE_TASK_CAPTION:
    return Caption;
  case VCORE_TASK_DETAILED_CAPTION:
    return DetailedCaption;
  case VCORE_TASK_OCR:
    return custom_text ? std::string("<OCR>") : OCR;
  case VCORE_TASK_OBJECT_DETECTION:
    return ObjectDetection;
  case VCORE_TASK_DENSE_REGION_CAPTION:
    return DenseRegionCaption;
  case VCORE_TASK_REGION_PROPOSAL:
    return RegionProposal;
  case VCORE_TASK_VQA:
    if (custom_text) {
      return "<VQA>" + std::string(custom_text);
    }
    return "<VQA>";
  default:
    return Caption;
  }
}

/* ============================================================================
 * VLM Engine Implementation
 * ============================================================================
 */

VLMEnginePtr VLMEngine::Create(const Config &config) {
  auto engine = std::unique_ptr<VLMEngine>(new VLMEngine());
  if (!engine->Initialize(config)) {
    return nullptr;
  }
  return engine;
}

VLMEngine::~VLMEngine() {
  tokenizer_.reset();
  model_.reset();
}

bool VLMEngine::Initialize(const Config &config) {
  config_ = config;

  if (config_.model_path.empty()) {
    config_.model_path = "models/florence-2-base";
  }

  try {
    std::cerr << "Initializing ORT GenAI..." << std::endl;
    Ort::InitApi();
    Oga::SetLogBool("enabled", true);

    std::cerr << "Loading Model from " << config_.model_path << "..."
              << std::endl;
    model_ = OgaModel::Create(config_.model_path.c_str());
    if (model_) {
      std::cerr << "Model created successfully. Type: " << model_->GetType().p_
                << std::endl;
    } else {
      std::cerr << "Model is NULL!" << std::endl;
      return false;
    }

    std::cerr << "Loading Tokenizer..." << std::endl;
    tokenizer_ = OgaTokenizer::Create(*model_);

    image_size_ = 768;

  } catch (const std::exception &e) {
    last_error_ = std::string("Failed to initialize: ") + e.what();
    std::cerr << "ERROR: " << last_error_ << std::endl;
    return false;
  }

  initialized_ = true;
  return true;
}

VLMEngine::Result VLMEngine::RunInference(const vcore_image_t &image,
                                          vcore_task_t task,
                                          const char *custom_prompt) {
  Result result;

  if (!initialized_) {
    result.error = VCORE_ERROR_MODEL_LOAD_FAILED;
    result.error_message = "Engine not initialized";
    return result;
  }

  auto start_time = std::chrono::high_resolution_clock::now();

  try {
    // 1. Prepare Prompt
    std::string prompt = TaskPrompt::GetPrompt(task, custom_prompt);

    // 2. Preprocess Image
    std::vector<float> pixel_values;
    if (!PreprocessImage(image, pixel_values, image_size_, image_size_)) {
      throw std::runtime_error("Image preprocessing failed");
    }

    // 3. Create Generator Params
    auto params = OgaGeneratorParams::Create(*model_);
    params->SetSearchOption(
        "max_length",
        static_cast<double>(config_.max_tokens > 0 ? config_.max_tokens : 128));
    params->SetSearchOption("num_beams", 1.0);
    params->SetSearchOptionBool("do_sample", false);

    // 5. Create Generator
    std::cerr << "Creating Generator..." << std::endl;
    if (!model_)
      std::cerr << "Model is null!" << std::endl;
    if (!params)
      std::cerr << "Params is null!" << std::endl;
    auto generator = OgaGenerator::Create(*model_, *params);
    std::cerr << "Generator created." << std::endl;

    // 6. Set Inputs
    std::cerr << "Setting pixel_values..." << std::endl;
    // a. Pixel Values
    // Note: Florence-2 expects [batch, channels, height, width]
    int64_t v_input_shape[] = {1, 3, (int64_t)image_size_,
                               (int64_t)image_size_};
    auto v_input_tensor = OgaTensor::Create(
        pixel_values.data(), std::span<const int64_t>(v_input_shape, 4),
        OgaElementType_float32);
    generator->SetModelInput("pixel_values", *v_input_tensor);

    // b. Tokenize and Set Input Sequences
    auto sequences = OgaSequences::Create();
    tokenizer_->Encode(prompt.c_str(), *sequences);
    generator->AppendTokenSequences(*sequences);

    // 6. Generate
    std::cerr << "Generating tokens..." << std::endl;

    while (!generator->IsDone()) {
      generator->GenerateNextToken();
    }

    // 7. Decode
    size_t num_seq = generator->GetSequenceCount(0);
    const int32_t *seq_data = generator->GetSequenceData(0);
    if (num_seq > 0) {
      // Decode the generated sequence (skip the prompt)
      size_t prompt_len = sequences->SequenceCount(0);
      if (num_seq > prompt_len) {
        auto decoded =
            tokenizer_->Decode(seq_data + prompt_len, num_seq - prompt_len);
        result.text = std::string(decoded.p_);
        result.tokens_generated = static_cast<uint32_t>(num_seq - prompt_len);
      } else {
        result.text = "";
      }
    }

  } catch (const std::exception &e) {
    result.error = VCORE_ERROR_INFERENCE_FAILED;
    result.error_message = e.what();
    std::cerr << "Inference Exception: " << e.what() << std::endl;
    return result;
  }

  auto end_time = std::chrono::high_resolution_clock::now();
  result.latency_ms =
      std::chrono::duration<double, std::milli>(end_time - start_time).count();

  if (result.tokens_generated > 0) {
    result.tokens_per_second =
        result.tokens_generated / (result.latency_ms / 1000.0);
  }

  return result;
}

VLMEngine::Result
VLMEngine::RunInferenceWithPrompt(const vcore_image_t &image,
                                  const std::string &prompt_text) {
  return RunInference(image, VCORE_TASK_CAPTION, prompt_text.c_str());
}

std::string VLMEngine::GetModelInfo() const {
  return "Model: Florence-2 (OgaGenerator Pipeline)\n"
         "Image Size: " +
         std::to_string(image_size_) + "x" + std::to_string(image_size_) +
         "\n"
         "Max Tokens: " +
         std::to_string(config_.max_tokens);
}

VLMEngine::MemoryStats VLMEngine::GetMemoryStats() const {
  MemoryStats stats;
  stats.current_mb = 1536;
  stats.peak_mb = peak_memory_mb_;
  return stats;
}

bool VLMEngine::PreprocessImage(const vcore_image_t &image,
                                std::vector<float> &output_buffer,
                                int target_width, int target_height) {
  if (!image.data || image.width <= 0 || image.height <= 0)
    return false;
  output_buffer = PreprocessImageForFlorence2FromBuffer(
      image.data, image.width, image.height, target_width);
  return !output_buffer.empty();
}

void VLMEngine::ConfigureCoreMLProvider(void *session_options) {}

std::string TaskToFlorence2Prompt(vcore_task_t task, const char *custom_text) {
  return VLMEngine::TaskPrompt::GetPrompt(task, custom_text);
}

std::string ParseFlorence2Output(const std::string &raw_output) {
  return raw_output;
}

} // namespace vcore
