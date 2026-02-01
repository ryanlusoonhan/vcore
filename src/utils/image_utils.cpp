/**
 * @file image_utils.cpp
 * @brief Image processing utilities implementation
 * 
 * Implements image loading, preprocessing, and format conversion.
 * Uses stb_image for loading and custom SIMD-optimized routines.
 */

#include "image_utils.h"

#include <algorithm>
#include <cstring>
#include <cmath>

// stb_image for image loading
// Note: Implementation is in third_party/stb_image.c to avoid duplicate symbols
#include <stb_image.h>

// Platform-specific includes
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif

namespace vcore {

/* ============================================================================
 * Image Loading
 * ============================================================================ */

std::vector<uint8_t> LoadImageFromFile(
    const std::string& path,
    int* out_width,
    int* out_height,
    int desired_channels
) {
    int width, height, channels;
    unsigned char* data = stbi_load(path.c_str(), &width, &height, &channels, desired_channels);
    
    if (!data) {
        return {};
    }
    
    *out_width = width;
    *out_height = height;
    
    int output_channels = (desired_channels == 0) ? channels : desired_channels;
    size_t size = width * height * output_channels;
    
    std::vector<uint8_t> result(data, data + size);
    stbi_image_free(data);
    
    return result;
}

std::vector<uint8_t> LoadImageFromMemory(
    const uint8_t* data,
    size_t size,
    int* out_width,
    int* out_height,
    int desired_channels
) {
    int width, height, channels;
    unsigned char* decoded = stbi_load_from_memory(data, static_cast<int>(size), 
                                                    &width, &height, &channels, 
                                                    desired_channels);
    
    if (!decoded) {
        return {};
    }
    
    *out_width = width;
    *out_height = height;
    
    int output_channels = (desired_channels == 0) ? channels : desired_channels;
    size_t output_size = width * height * output_channels;
    
    std::vector<uint8_t> result(decoded, decoded + output_size);
    stbi_image_free(decoded);
    
    return result;
}

/* ============================================================================
 * Image Preprocessing
 * ============================================================================ */

bool PreprocessImage(
    const uint8_t* input,
    int in_width,
    int in_height,
    int target_width,
    int target_height,
    std::vector<float>& output,
    NormalizeType normalize_type
) {
    if (!input || in_width <= 0 || in_height <= 0) {
        return false;
    }
    
    // Resize
    std::vector<uint8_t> resized(target_width * target_height * 3);
    if (!ResizeImage(input, in_width, in_height, 3, resized.data(), target_width, target_height)) {
        return false;
    }
    
    // Normalize
    output.resize(target_width * target_height * 3);
    
    switch (normalize_type) {
        case NormalizeType::ZERO_ONE:
            for (size_t i = 0; i < resized.size(); ++i) {
                output[i] = resized[i] / 255.0f;
            }
            break;
            
        case NormalizeType::NEG_ONE_ONE:
            NormalizeImageNegOneToOne(resized.data(), output.data(), 
                                       target_width, target_height, 3);
            break;
            
        case NormalizeType::IMAGENET:
            NormalizeImageImageNet(resized.data(), output.data(),
                                   target_width, target_height, 3);
            break;
    }
    
    return true;
}

bool ResizeImage(
    const uint8_t* input,
    int in_width,
    int in_height,
    int channels,
    uint8_t* output,
    int out_width,
    int out_height
) {
    if (!input || !output || in_width <= 0 || in_height <= 0 || out_width <= 0 || out_height <= 0) {
        return false;
    }
    
    // Simple bilinear interpolation
    float x_ratio = static_cast<float>(in_width) / out_width;
    float y_ratio = static_cast<float>(in_height) / out_height;
    
    for (int y = 0; y < out_height; ++y) {
        for (int x = 0; x < out_width; ++x) {
            float src_x = x * x_ratio;
            float src_y = y * y_ratio;
            
            int x0 = static_cast<int>(src_x);
            int y0 = static_cast<int>(src_y);
            int x1 = std::min(x0 + 1, in_width - 1);
            int y1 = std::min(y0 + 1, in_height - 1);
            
            float fx = src_x - x0;
            float fy = src_y - y0;
            
            for (int c = 0; c < channels; ++c) {
                float v00 = input[(y0 * in_width + x0) * channels + c];
                float v01 = input[(y0 * in_width + x1) * channels + c];
                float v10 = input[(y1 * in_width + x0) * channels + c];
                float v11 = input[(y1 * in_width + x1) * channels + c];
                
                float v0 = v00 + fx * (v01 - v00);
                float v1 = v10 + fx * (v11 - v10);
                float v = v0 + fy * (v1 - v0);
                
                output[(y * out_width + x) * channels + c] = static_cast<uint8_t>(v + 0.5f);
            }
        }
    }
    
    return true;
}

bool ConvertPixelFormat(
    const uint8_t* input,
    vcore_pixel_format_t in_format,
    uint8_t* output,
    vcore_pixel_format_t out_format,
    int width,
    int height
) {
    if (!input || !output || width <= 0 || height <= 0) {
        return false;
    }
    
    if (in_format == out_format) {
        size_t size = width * height * (in_format == VCORE_FORMAT_GRAY ? 1 : 
                                        (in_format == VCORE_FORMAT_RGBA || in_format == VCORE_FORMAT_BGRA) ? 4 : 3);
        std::memcpy(output, input, size);
        return true;
    }
    
    // BGR to RGB
    if (in_format == VCORE_FORMAT_BGR && out_format == VCORE_FORMAT_RGB) {
        for (int i = 0; i < width * height; ++i) {
            output[i * 3 + 0] = input[i * 3 + 2];
            output[i * 3 + 1] = input[i * 3 + 1];
            output[i * 3 + 2] = input[i * 3 + 0];
        }
        return true;
    }
    
    // RGB to BGR
    if (in_format == VCORE_FORMAT_RGB && out_format == VCORE_FORMAT_BGR) {
        for (int i = 0; i < width * height; ++i) {
            output[i * 3 + 0] = input[i * 3 + 2];
            output[i * 3 + 1] = input[i * 3 + 1];
            output[i * 3 + 2] = input[i * 3 + 0];
        }
        return true;
    }
    
    // RGBA to RGB
    if (in_format == VCORE_FORMAT_RGBA && out_format == VCORE_FORMAT_RGB) {
        for (int i = 0; i < width * height; ++i) {
            output[i * 3 + 0] = input[i * 4 + 0];
            output[i * 3 + 1] = input[i * 4 + 1];
            output[i * 3 + 2] = input[i * 4 + 2];
        }
        return true;
    }
    
    // Grayscale to RGB
    if (in_format == VCORE_FORMAT_GRAY && out_format == VCORE_FORMAT_RGB) {
        for (int i = 0; i < width * height; ++i) {
            output[i * 3 + 0] = input[i];
            output[i * 3 + 1] = input[i];
            output[i * 3 + 2] = input[i];
        }
        return true;
    }
    
    // Add more conversions as needed
    return false;
}

/* ============================================================================
 * Format Conversion
 * ============================================================================ */

void HWCtoCHW(
    const float* input,
    float* output,
    int height,
    int width,
    int channels
) {
    for (int c = 0; c < channels; ++c) {
        for (int h = 0; h < height; ++h) {
            for (int w = 0; w < width; ++w) {
                output[c * height * width + h * width + w] = 
                    input[h * width * channels + w * channels + c];
            }
        }
    }
}

void CHWtoHWC(
    const float* input,
    float* output,
    int channels,
    int height,
    int width
) {
    for (int h = 0; h < height; ++h) {
        for (int w = 0; w < width; ++w) {
            for (int c = 0; c < channels; ++c) {
                output[h * width * channels + w * channels + c] = 
                    input[c * height * width + h * width + w];
            }
        }
    }
}

void NormalizeImageNegOneToOne(
    const uint8_t* input,
    float* output,
    int width,
    int height,
    int channels
) {
    size_t size = width * height * channels;
    
#ifdef __APPLE__
    // Use Accelerate framework for faster conversion
    // vImageConvert_8UtoF to convert uint8 to float
    // Then vDSP to scale and offset
    
    vImage_Buffer src = {
        const_cast<uint8_t*>(input),
        static_cast<vImagePixelCount>(height),
        static_cast<vImagePixelCount>(width),
        static_cast<size_t>(width * channels)
    };
    
    vImage_Buffer dst = {
        output,
        static_cast<vImagePixelCount>(height),
        static_cast<vImagePixelCount>(width),
        static_cast<size_t>(width * channels * sizeof(float))
    };
    
    // Convert 8-bit to float manually (vImageConvert_8UtoF not available on all macOS versions)
    // Then scale: x / 255.0f * 2.0f - 1.0f
    for (size_t i = 0; i < size; ++i) {
        output[i] = (input[i] / 255.0f) * 2.0f - 1.0f;
    }
#else
    // Generic implementation
    for (size_t i = 0; i < size; ++i) {
        output[i] = (input[i] / 255.0f) * 2.0f - 1.0f;
    }
#endif
}

void NormalizeImageImageNet(
    const uint8_t* input,
    float* output,
    int width,
    int height,
    int channels
) {
    // ImageNet normalization: (x - mean) / std
    // mean = [0.485, 0.456, 0.406]
    // std = [0.229, 0.224, 0.225]
    
    const float mean[3] = {0.485f, 0.456f, 0.406f};
    const float std[3] = {0.229f, 0.224f, 0.225f};
    
    size_t pixels = width * height;
    
    for (size_t p = 0; p < pixels; ++p) {
        for (int c = 0; c < channels && c < 3; ++c) {
            float val = input[p * channels + c] / 255.0f;
            output[c * pixels + p] = (val - mean[c]) / std[c];
        }
    }
}

/* ============================================================================
 * macOS Accelerate Framework
 * ============================================================================ */

#ifdef __APPLE__

namespace accelerate {

/* ============================================================================
 * Florence-2 Image Preprocessing
 * ============================================================================ */

// Resize using vImage for high-quality resizing
bool ResizeImageAccelerateHighQuality(
    const uint8_t* input,
    int in_width,
    int in_height,
    uint8_t* output,
    int out_width,
    int out_height
) {
    if (in_width <= 0 || in_height <= 0 || out_width <= 0 || out_height <= 0) {
        return false;
    }

    vImage_Buffer src = {
        const_cast<uint8_t*>(input),
        static_cast<vImagePixelCount>(in_height),
        static_cast<vImagePixelCount>(in_width),
        static_cast<size_t>(in_width * 3)  // RGB
    };

    vImage_Buffer dst = {
        output,
        static_cast<vImagePixelCount>(out_height),
        static_cast<vImagePixelCount>(out_width),
        static_cast<size_t>(out_width * 3)  // RGB
    };

    // For RGB, we need to use planar format or ARGB interleaved
    // vImageScale works with planar 8-bit, so we need to convert
    vImage_Error err = vImageScale_Planar8(
        &src, &dst, nullptr,
        kvImageHighQualityResampling | kvImageDoNotTile
    );

    return err == kvImageNoError;
}

// Convert interleaved RGB to planar format
void RGBInterleavedToPlanar(
    const uint8_t* interleaved,
    uint8_t* planar_r,
    uint8_t* planar_g,
    uint8_t* planar_b,
    int width,
    int height
) {
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            size_t idx = (y * width + x) * 3;
            planar_r[y * width + x] = interleaved[idx + 0];
            planar_g[y * width + x] = interleaved[idx + 1];
            planar_b[y * width + x] = interleaved[idx + 2];
        }
    }
}

// Convert planar format to interleaved RGB
void RGBPlanarToInterleaved(
    const uint8_t* planar_r,
    const uint8_t* planar_g,
    const uint8_t* planar_b,
    uint8_t* interleaved,
    int width,
    int height
) {
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            size_t idx = (y * width + x) * 3;
            interleaved[idx + 0] = planar_r[y * width + x];
            interleaved[idx + 1] = planar_g[y * width + x];
            interleaved[idx + 2] = planar_b[y * width + x];
        }
    }
}

} // namespace accelerate

#endif // __APPLE__

/* ============================================================================
 * Florence-2 Image Preprocessing
 * ============================================================================ */

std::vector<float> PreprocessImageForFlorence2(
    const std::string& image_path,
    int target_size
) {
    std::vector<float> result;

    // Load image using stb_image
    int width, height, channels;
    unsigned char* data = stbi_load(image_path.c_str(), &width, &height, &channels, 3);

    if (!data) {
        return result;
    }

    result = PreprocessImageForFlorence2FromBuffer(
        data, width, height, target_size
    );

    stbi_image_free(data);
    return result;
}

std::vector<float> PreprocessImageForFlorence2FromBuffer(
    const uint8_t* image_data,
    int in_width,
    int in_height,
    int target_size
) {
    std::vector<float> result;

    // Florence-2 uses 768x768 for base model
    int target_width = target_size;
    int target_height = target_size;

    // Resize image to target size
    std::vector<uint8_t> resized(target_width * target_height * 3);

#ifdef __APPLE__
    // Use Accelerate framework on macOS for high-quality resize
    // First convert interleaved to planar
    std::vector<uint8_t> planar_r(target_width * target_height);
    std::vector<uint8_t> planar_g(target_width * target_height);
    std::vector<uint8_t> planar_b(target_width * target_height);

    // Resize each channel separately
    vImage_Buffer src_r = { const_cast<uint8_t*>(image_data), static_cast<vImagePixelCount>(in_height), static_cast<vImagePixelCount>(in_width), static_cast<size_t>(in_width) };
    vImage_Buffer src_g = { const_cast<uint8_t*>(image_data + 1), static_cast<vImagePixelCount>(in_height), static_cast<vImagePixelCount>(in_width), static_cast<size_t>(in_width) };
    vImage_Buffer src_b = { const_cast<uint8_t*>(image_data + 2), static_cast<vImagePixelCount>(in_height), static_cast<vImagePixelCount>(in_width), static_cast<size_t>(in_width) };

    vImage_Buffer dst_r = { planar_r.data(), static_cast<vImagePixelCount>(target_height), static_cast<vImagePixelCount>(target_width), static_cast<size_t>(target_width) };
    vImage_Buffer dst_g = { planar_g.data(), static_cast<vImagePixelCount>(target_height), static_cast<vImagePixelCount>(target_width), static_cast<size_t>(target_width) };
    vImage_Buffer dst_b = { planar_b.data(), static_cast<vImagePixelCount>(target_height), static_cast<vImagePixelCount>(target_width), static_cast<size_t>(target_width) };

    // Resize with high quality
    vImageScale_Planar8(&src_r, &dst_r, nullptr, kvImageHighQualityResampling);
    vImageScale_Planar8(&src_g, &dst_g, nullptr, kvImageHighQualityResampling);
    vImageScale_Planar8(&src_b, &dst_b, nullptr, kvImageHighQualityResampling);

    // Convert back to interleaved
    accelerate::RGBPlanarToInterleaved(
        planar_r.data(), planar_g.data(), planar_b.data(),
        resized.data(), target_width, target_height
    );
#else
    // Fallback to generic resize
    if (!ResizeImage(image_data, in_width, in_height, 3,
                    resized.data(), target_width, target_height)) {
        return result;
    }
#endif

    // Normalize using ImageNet mean and std
    // mean = [0.485, 0.456, 0.406]
    // std = [0.229, 0.224, 0.225]
    const float mean[3] = {0.485f, 0.456f, 0.406f};
    const float std[3] = {0.229f, 0.224f, 0.225f};

    size_t total_pixels = static_cast<size_t>(target_width) * target_height;
    result.resize(total_pixels * 3);

    for (size_t i = 0; i < total_pixels; ++i) {
        // Normalize each channel: (pixel / 255.0 - mean) / std
        // This gives us values in approximately [-2.0, 2.0] range
        for (int c = 0; c < 3; ++c) {
            float pixel_value = resized[i * 3 + c] / 255.0f;
            result[c * total_pixels + i] = (pixel_value - mean[c]) / std[c];
        }
    }

    return result;
}

#ifdef __APPLE__

namespace accelerate {

bool ResizeImageAccelerate(
    const uint8_t* input,
    int in_width,
    int in_height,
    uint8_t* output,
    int out_width,
    int out_height,
    int channels
) {
    if (channels != 1 && channels != 3 && channels != 4) {
        return false;
    }
    
    vImage_Buffer src = {
        const_cast<uint8_t*>(input),
        static_cast<vImagePixelCount>(in_height),
        static_cast<vImagePixelCount>(in_width),
        static_cast<size_t>(in_width * channels)
    };
    
    vImage_Buffer dst = {
        output,
        static_cast<vImagePixelCount>(out_height),
        static_cast<vImagePixelCount>(out_width),
        static_cast<size_t>(out_width * channels)
    };
    
    vImage_Error err;
    
    if (channels == 1) {
        err = vImageScale_Planar8(&src, &dst, nullptr, kvImageHighQualityResampling);
    } else if (channels == 3) {
        err = vImageScale_ARGB8888(&src, &dst, nullptr, kvImageHighQualityResampling);
    } else {
        err = vImageScale_ARGB8888(&src, &dst, nullptr, kvImageHighQualityResampling);
    }
    
    return err == kvImageNoError;
}

void NormalizeImageAccelerate(
    const uint8_t* input,
    float* output,
    int width,
    int height,
    int channels,
    float scale,
    float bias
) {
    vImage_Buffer src = {
        const_cast<uint8_t*>(input),
        static_cast<vImagePixelCount>(height),
        static_cast<vImagePixelCount>(width),
        static_cast<size_t>(width * channels)
    };
    
    vImage_Buffer dst = {
        output,
        static_cast<vImagePixelCount>(height),
        static_cast<vImagePixelCount>(width),
        static_cast<size_t>(width * channels * sizeof(float))
    };
    
    // Convert 8-bit to float manually with scale and bias
    size_t total_size = width * height * channels;
    for (size_t i = 0; i < total_size; ++i) {
        output[i] = input[i] * scale + bias;
    }
}

} // namespace accelerate

#endif // __APPLE__

/* ============================================================================
 * Image Info
 * ============================================================================ */

bool GetImageDimensions(
    const std::string& path,
    int* width,
    int* height,
    int* channels
) {
    int w, h, c;
    if (!stbi_info(path.c_str(), &w, &h, &c)) {
        return false;
    }
    
    if (width) *width = w;
    if (height) *height = h;
    if (channels) *channels = c;
    
    return true;
}

bool ValidateImageBuffer(const vcore_image_t* image) {
    if (!image) {
        return false;
    }
    
    if (!image->data) {
        return false;
    }
    
    if (image->width <= 0 || image->height <= 0) {
        return false;
    }
    
    if (image->channels != 1 && image->channels != 3 && image->channels != 4) {
        return false;
    }
    
    // Check for reasonable dimensions (prevent overflow)
    if (image->width > 16384 || image->height > 16384) {
        return false;
    }
    
    // Validate stride
    int expected_stride = image->width * image->channels;
    if (image->stride < expected_stride) {
        return false;
    }
    
    return true;
}

} // namespace vcore
