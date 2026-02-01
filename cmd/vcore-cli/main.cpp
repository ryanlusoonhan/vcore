#include <chrono>
#include <iostream>
#include <string>
#include <vector>

#include "image_utils.h"
#include "vcore_types.h"
#include "vlm_engine.h"

int main(int argc, char *argv[]) {
  if (argc < 3) {
    std::cerr << "Usage: " << argv[0] << " <model_path> <image_path> [prompt]"
              << std::endl;
    std::cerr << "Example: " << argv[0]
              << " ./models/florence-2-base ./test.jpg \"<CAPTION>\""
              << std::endl;
    return 1;
  }

  std::string model_path = argv[1];
  std::string image_path = argv[2];
  std::string prompt = (argc > 3) ? argv[3] : "<CAPTION>";

  std::cout << "--- V-Core VLM Testing CLI ---" << std::endl;
  std::cout << "Model: " << model_path << std::endl;
  std::cout << "Image: " << image_path << std::endl;
  std::cout << "Prompt: " << prompt << std::endl;

  // Initialize Engine
  vcore::VLMEngine::Config config;
  config.model_path = model_path;
  config.provider = VCORE_PROVIDER_COREML;
  config.max_tokens = 256;
  config.temperature = 0.0f;

  std::cout << "Initializing engine..." << std::endl;
  auto engine = vcore::VLMEngine::Create(config);
  if (!engine) {
    std::cerr << "Failed to initialize engine. Check if model exists at "
              << model_path << std::endl;
    return 1;
  }

  // Load image metadata
  int width, height, channels;
  if (!vcore::GetImageDimensions(image_path, &width, &height, &channels)) {
    std::cerr << "Failed to load image metadata: " << image_path << std::endl;
    return 1;
  }

  // Load image data
  std::cout << "Loading image (" << width << "x" << height << ")..."
            << std::endl;
  auto image_data = vcore::LoadImageFromFile(image_path, &width, &height, 3);
  if (image_data.empty()) {
    std::cerr << "Failed to load image data." << std::endl;
    return 1;
  }

  // Create image descriptor
  vcore_image_t image;
  image.data = image_data.data();
  image.width = width;
  image.height = height;
  image.channels = 3;
  image.stride = width * 3;
  image.format = VCORE_FORMAT_RGB;

  // Run Inference
  std::cout << "Running inference..." << std::endl;
  auto result = engine->RunInference(image, VCORE_TASK_CAPTION, prompt.c_str());

  if (result.error != VCORE_OK) {
    std::cerr << "Inference failed: " << result.error_message << std::endl;
    return 1;
  }

  std::cout << "\n--- Result ---" << std::endl;
  std::cout << result.text << std::endl;
  std::cout << "--------------" << std::endl;
  std::cout << "Latency: " << result.latency_ms << " ms" << std::endl;
  std::cout << "Tokens generated: " << result.tokens_generated << std::endl;
  std::cout << "Throughput: " << result.tokens_per_second << " tokens/sec"
            << std::endl;

  return 0;
}
