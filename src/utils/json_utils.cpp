/**
 * @file json_utils.cpp
 * @brief JSON serialization utilities implementation
 * 
 * Provides standardized JSON output formatting without external dependencies.
 */

#include "json_utils.h"

#include <sstream>
#include <iomanip>
#include <cstring>

namespace vcore {

/* ============================================================================
 * JSON Builder Implementation
 * ============================================================================ */

JSONBuilder::JSONBuilder() {
    stream_ << "{";
}

JSONBuilder& JSONBuilder::Add(const std::string& key, int64_t value) {
    AddCommaIfNeeded();
    stream_ << "\"" << key << "\":" << value;
    needs_comma_ = true;
    return *this;
}

JSONBuilder& JSONBuilder::Add(const std::string& key, double value) {
    AddCommaIfNeeded();
    stream_ << "\"" << key << "\":" << std::fixed << std::setprecision(2) << value;
    needs_comma_ = true;
    return *this;
}

JSONBuilder& JSONBuilder::Add(const std::string& key, const std::string& value) {
    AddCommaIfNeeded();
    stream_ << "\"" << key << "\":\"";
    EscapeString(value, stream_);
    stream_ << "\"";
    needs_comma_ = true;
    return *this;
}

JSONBuilder& JSONBuilder::Add(const std::string& key, const char* value) {
    if (value) {
        return Add(key, std::string(value));
    } else {
        return AddNull(key);
    }
}

JSONBuilder& JSONBuilder::Add(const std::string& key, bool value) {
    AddCommaIfNeeded();
    stream_ << "\"" << key << "\":" << (value ? "true" : "false");
    needs_comma_ = true;
    return *this;
}

JSONBuilder& JSONBuilder::AddNull(const std::string& key) {
    AddCommaIfNeeded();
    stream_ << "\"" << key << "\":null";
    needs_comma_ = true;
    return *this;
}

JSONBuilder& JSONBuilder::StartArray(const std::string& key) {
    AddCommaIfNeeded();
    stream_ << "\"" << key << "\":[";
    container_stack_.push_back('[');
    needs_comma_ = false;
    return *this;
}

JSONBuilder& JSONBuilder::EndArray() {
    if (!container_stack_.empty() && container_stack_.back() == '[') {
        container_stack_.pop_back();
    }
    stream_ << "]";
    needs_comma_ = true;
    return *this;
}

JSONBuilder& JSONBuilder::StartObject(const std::string& key) {
    AddCommaIfNeeded();
    stream_ << "\"" << key << "\":{";
    container_stack_.push_back('{');
    needs_comma_ = false;
    return *this;
}

JSONBuilder& JSONBuilder::StartObject() {
    AddCommaIfNeeded();
    stream_ << "{";
    container_stack_.push_back('{');
    needs_comma_ = false;
    return *this;
}

JSONBuilder& JSONBuilder::EndObject() {
    if (!container_stack_.empty() && container_stack_.back() == '{') {
        container_stack_.pop_back();
    }
    stream_ << "}";
    needs_comma_ = true;
    return *this;
}

JSONBuilder& JSONBuilder::AddDetection(const vcore_detection_t& detection) {
    AddCommaIfNeeded();
    stream_ << "{";
    needs_comma_ = false;
    
    Add("label", detection.label ? detection.label : "");
    
    // box_2d array
    AddCommaIfNeeded();
    stream_ << "\"box_2d\":[";
    stream_ << std::fixed << std::setprecision(4);
    stream_ << detection.box_2d[0] << ","
            << detection.box_2d[1] << ","
            << detection.box_2d[2] << ","
            << detection.box_2d[3];
    stream_ << "],";
    needs_comma_ = false;
    
    Add("score", detection.score);
    
    stream_ << "}";
    needs_comma_ = true;
    return *this;
}

std::string JSONBuilder::ToString() const {
    std::string result = stream_.str();
    // Close any open containers
    std::string temp = result;
    for (auto it = container_stack_.rbegin(); it != container_stack_.rend(); ++it) {
        if (*it == '{') {
            temp += "}";
        } else if (*it == '[') {
            temp += "]";
        }
    }
    // Close root object if needed
    if (temp.back() != '}') {
        temp += "}";
    }
    return temp;
}

void JSONBuilder::Clear() {
    stream_.str("");
    stream_ << "{";
    container_stack_.clear();
    needs_comma_ = false;
}

void JSONBuilder::EscapeString(const std::string& input, std::ostream& output) {
    for (char c : input) {
        switch (c) {
            case '"': output << "\\\""; break;
            case '\\': output << "\\\\"; break;
            case '\b': output << "\\b"; break;
            case '\f': output << "\\f"; break;
            case '\n': output << "\\n"; break;
            case '\r': output << "\\r"; break;
            case '\t': output << "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    output << "\\u" << std::hex << std::setw(4) << std::setfill('0') 
                           << static_cast<int>(c) << std::dec;
                } else {
                    output << c;
                }
        }
    }
}

void JSONBuilder::AddCommaIfNeeded() {
    if (needs_comma_) {
        stream_ << ",";
    }
}

/* ============================================================================
 * Result Serialization
 * ============================================================================ */

std::string SerializeResult(const vcore_result_t& result) {
    JSONBuilder builder;
    
    builder.Add("frame_id", result.frame_id);
    builder.Add("latency_ms", result.latency_ms);
    builder.Add("task", vcore_task_to_string(result.task));
    
    if (result.text) {
        builder.Add("text", result.text);
    } else {
        builder.AddNull("text");
    }
    
    // Detections array
    builder.StartArray("detections");
    if (result.detections && result.num_detections > 0) {
        for (uint32_t i = 0; i < result.num_detections; ++i) {
            builder.AddDetection(result.detections[i]);
        }
    }
    builder.EndArray();
    
    builder.Add("error_code", static_cast<int64_t>(result.error_code));
    
    if (result.error_message) {
        builder.Add("error_message", result.error_message);
    } else {
        builder.AddNull("error_message");
    }
    
    return builder.ToString();
}

std::string SerializeVLMResult(const VLMResult& result) {
    JSONBuilder builder;
    
    builder.Add("frame_id", result.frame_id);
    builder.Add("latency_ms", result.latency_ms);
    builder.Add("task", vcore_task_to_string(result.task));
    builder.Add("text", result.text);
    builder.Add("tokens_generated", static_cast<int64_t>(result.tokens_generated));
    builder.Add("tokens_per_second", result.tokens_per_second);
    builder.Add("error_code", static_cast<int64_t>(result.error));
    
    if (!result.error_message.empty()) {
        builder.Add("error_message", result.error_message);
    } else {
        builder.AddNull("error_message");
    }
    
    return builder.ToString();
}

std::string SerializeDetectionResult(const DetectionResult& result) {
    JSONBuilder builder;
    
    builder.Add("frame_id", result.frame_id);
    builder.Add("latency_ms", result.latency_ms);
    
    // Detections array
    builder.StartArray("detections");
    for (const auto& det : result.detections) {
        builder.AddDetection(det);
    }
    builder.EndArray();
    
    builder.Add("error_code", static_cast<int64_t>(result.error));
    
    if (!result.error_message.empty()) {
        builder.Add("error_message", result.error_message);
    } else {
        builder.AddNull("error_message");
    }
    
    return builder.ToString();
}

std::string SerializeError(vcore_error_t error_code, const std::string& error_message, int64_t frame_id) {
    JSONBuilder builder;
    
    builder.Add("frame_id", frame_id);
    builder.Add("latency_ms", 0.0);
    builder.Add("task", "unknown");
    builder.AddNull("text");
    builder.StartArray("detections").EndArray();
    builder.Add("error_code", static_cast<int64_t>(error_code));
    builder.Add("error_message", error_message);
    
    return builder.ToString();
}

/* ============================================================================
 * C-API String Management
 * ============================================================================ */

char* AllocateCString(const std::string& str) {
    char* result = new char[str.size() + 1];
    std::strcpy(result, str.c_str());
    return result;
}

void FreeCString(const char* str) {
    delete[] str;
}

} // namespace vcore

/* ============================================================================
 * C-API Implementation
 * ============================================================================ */

extern "C" {

char* vcore_json_serialize_result(const vcore_result_t* result) {
    if (!result) {
        return vcore::AllocateCString(vcore::SerializeError(
            VCORE_ERROR_INVALID_ARGUMENT, "Null result pointer"
        ));
    }
    
    std::string json = vcore::SerializeResult(*result);
    return vcore::AllocateCString(json);
}

char* vcore_json_create_error(vcore_error_t error_code, const char* message) {
    std::string json = vcore::SerializeError(
        error_code, 
        message ? message : "Unknown error"
    );
    return vcore::AllocateCString(json);
}

} // extern "C"
