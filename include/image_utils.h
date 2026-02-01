/**
 * @file image_utils.h
 * @brief Image processing utilities
 * 
 * Provides image loading, preprocessing, and format conversion
 * optimized for vision model inference.
 */

#ifndef IMAGE_UTILS_H
#define IMAGE_UTILS_H

#include "vcore_types.h"
#include <vector>
#include <string>
#include <cstdint>

namespace vcore {

/* ============================================================================
 * Image Loading
 * ============================================================================ */

/**
 * @brief Load image from file
 * 
 * Supports PNG, JPEG, BMP, and other common formats.
 * 
 * @param path File path
 * @param desired_channels 0=auto, 1=grayscale, 3=RGB, 4=RGBA
 * @return Loaded image data (RGB format), empty on error
 */
std::vector<uint8_t> LoadImageFromFile(
    const std::string& path,
    int* out_width,
    int* out_height,
    int desired_channels = 3
);

/**
 * @brief Load image from memory buffer
 */
std::vector<uint8_t> LoadImageFromMemory(
    const uint8_t* data,
    size_t size,
    int* out_width,
    int* out_height,
    int desired_channels = 3
);

/* ============================================================================
 * Image Preprocessing
 * ============================================================================ */

/**
 * @brief Preprocess image for vision model input
 * 
 * Performs:
 * - Resize to target dimensions
 * - Normalize to [0, 1] or [-1, 1] range
 * - Convert to model's expected format (usually NCHW)
 * 
 * @param input Input image data (RGB, HWC format)
 * @param in_width Input width
 * @param in_height Input height
 * @param target_width Target width
 * @param target_height Target height
 * @param output Output buffer (will be resized)
 * @param normalize_type Normalization type
 * @return true on success
 */
enum class NormalizeType {
    ZERO_ONE,      // [0, 1] range
    NEG_ONE_ONE,   // [-1, 1] range
    IMAGENET       // ImageNet normalization
};

bool PreprocessImage(
    const uint8_t* input,
    int in_width,
    int in_height,
    int target_width,
    int target_height,
    std::vector<float>& output,
    NormalizeType normalize_type = NormalizeType::ZERO_ONE
);

/**
 * @brief Resize image using bilinear interpolation
 */
bool ResizeImage(
    const uint8_t* input,
    int in_width,
    int in_height,
    int channels,
    uint8_t* output,
    int out_width,
    int out_height
);

/**
 * @brief Convert pixel format
 */
bool ConvertPixelFormat(
    const uint8_t* input,
    vcore_pixel_format_t in_format,
    uint8_t* output,
    vcore_pixel_format_t out_format,
    int width,
    int height
);

/* ============================================================================
 * Format Conversion
 * ============================================================================ */

/**
 * @brief Convert HWC to CHW format
 * 
 * Input:  [H, W, C] - height-major, interleaved channels
 * Output: [C, H, W] - channel-major, planar
 */
void HWCtoCHW(
    const float* input,
    float* output,
    int height,
    int width,
    int channels
);

/**
 * @brief Convert CHW to HWC format
 */
void CHWtoHWC(
    const float* input,
    float* output,
    int channels,
    int height,
    int width
);

/**
 * @brief Normalize image to [-1, 1] range (for Florence-2)
 * 
 * output = (input / 255.0) * 2 - 1
 */
void NormalizeImageNegOneToOne(
    const uint8_t* input,
    float* output,
    int width,
    int height,
    int channels
);

/**
 * @brief Normalize with ImageNet statistics
 */
void NormalizeImageImageNet(
    const uint8_t* input,
    float* output,
    int width,
    int height,
    int channels
);

/* ============================================================================
 * Florence-2 Image Preprocessing
 * ============================================================================ */

/**
 * @brief Preprocess image for Florence-2 model
 *
 * Performs:
 * - Load image using stb_image
 * - Resize to target size (default 768x768 for Florence-2 base)
 * - Normalize using ImageNet mean [0.485, 0.456, 0.406] and std [0.229, 0.224, 0.225]
 * - Output format: CHW (Channel, Height, Width) ready for ONNX Runtime
 *
 * @param image_path Path to the image file
 * @param target_size Target size for resizing (default 768)
 * @return Preprocessed image as float vector in CHW format
 */
std::vector<float> PreprocessImageForFlorence2(
    const std::string& image_path,
    int target_size = 768
);

/**
 * @brief Preprocess image from buffer for Florence-2 model
 *
 * @param image_data Input image buffer (RGB interleaved)
 * @param in_width Input width
 * @param in_height Input height
 * @param target_size Target size for resizing
 * @return Preprocessed image as float vector in CHW format
 */
std::vector<float> PreprocessImageForFlorence2FromBuffer(
    const uint8_t* image_data,
    int in_width,
    int in_height,
    int target_size = 768
);

/* ============================================================================
 * SIMD-Optimized Operations (macOS Accelerate)
 * ============================================================================ */

#ifdef __APPLE__
/**
 * @brief Use Accelerate framework for fast image processing
 */
namespace accelerate {

/**
 * @brief Fast image resize using vImage
 */
bool ResizeImageAccelerate(
    const uint8_t* input,
    int in_width,
    int in_height,
    uint8_t* output,
    int out_width,
    int out_height,
    int channels
);

/**
 * @brief Fast normalization using vImage
 */
void NormalizeImageAccelerate(
    const uint8_t* input,
    float* output,
    int width,
    int height,
    int channels,
    float scale,
    float bias
);

} // namespace accelerate
#endif // __APPLE__

/* ============================================================================
 * Image Info
 * ============================================================================ */

/**
 * @brief Get image dimensions without loading
 * 
 * @param path File path
 * @param width Output width
 * @param height Output height
 * @param channels Output channels
 * @return true if file is valid image
 */
bool GetImageDimensions(
    const std::string& path,
    int* width,
    int* height,
    int* channels
);

/**
 * @brief Validate image buffer
 */
bool ValidateImageBuffer(const vcore_image_t* image);

} // namespace vcore

#endif // IMAGE_UTILS_H
