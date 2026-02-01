# Software Design Document: V-Core (Vision-Core)

## 1. Introduction
### 1.1 Purpose
This document outlines the internal architecture for V-Core, a high-performance vision inference engine. It transitions vision models from "Research Python" into "Production Binaries" specifically optimized for edge devices and Apple Silicon.

### 1.2 Design Philosophy
*   **Platform-Specific Portability:** Single-executable distribution per target (macOS-Silicon, Linux-CUDA, Linux-CPU).
*   **VLM-First Performance:** Optimized handling of auto-regressive models (like Florence-2) using KV-caching.
*   **Memory Frugality:** Strict 8GB RAM budget through weight-mapping and shared memory buffers.
*   **Industrial Resilience:** Self-healing pipelines for flaky RTSP streams.

---

## 2. System Architecture Overview

V-Core uses a **Go-Orchestrated C++ Kernel**.

### 2.1 The "Platform-Specific Binary" Strategy
V-Core will not attempt a "Universal Binary" across OS families. Instead, it generates:
*   `vcore-darwin-arm64`: Statically linked with CoreML/Metal.
*   `vcore-linux-amd64-cuda`: Dynamically links to host CUDA/TensorRT drivers.
*   `vcore-linux-amd64-cpu`: Statically linked with OpenVINO/XNNPACK.

### 2.2 Layered Logic
1.  **Frontend (Go):** CLI, Model Registry (HuggingFace API), and the "Visualizer" MJPEG Streamer.
2.  **The Bridge (C-ABI):** A thin wrapper using `cgo` to pass frame pointers and configuration.
3.  **The Kernel (C++):** 
    *   **Generation Engine:** Powered by `onnxruntime-genai` for VLM loops.
    *   **Inference Engine:** Standard `onnxruntime` for CNN/YOLO models.
    *   **Ingest Engine:** FFmpeg-based hardware decoding with a watchdog.

---

## 3. Module Decomposition

### 3.1 V-Core Manager (Go)
*   **Registry:** Maps model aliases (e.g., `florence2`) to specific ONNX versions optimized for the local hardware.
*   **Downloader:** Handles multi-threaded downloads with SHA-256 verification.

### 3.2 Ingest & Watchdog (`vcore-ingest`)
*   **Hardware Decoder:** Uses `VideoToolbox` (macOS) or `NVDEC` (Linux) via FFmpeg.
*   **The Watchdog:** A dedicated Go routine monitors frame arrival. If the C++ decoder hangs (typical of RTSP timeouts), the Go routine terminates the C++ context and re-initializes the stream.
*   **Shared Buffer:** A 5-slot pre-allocated ring buffer.

### 3.3 Inference Kernel (`vcore-infer`)
To support Vision-Language Models (VLMs) like Florence-2, the kernel differentiates between two execution paths:
*   **Direct Path (CNN/YOLO):** Simple forward pass; outputs tensors.
*   **Generative Path (VLM):** Uses Microsoft’s `onnxruntime-genai` to manage:
    *   **Internal Tokenization:** Avoiding manual C++ tokenizer implementation.
    *   **KV-Caching:** Storing previous attention states in RAM to ensure sub-50ms token generation.
    *   **Logit Sampling:** Greedy/Beam search logic.

### 3.4 Visualizer & API (Go)
*   **MJPEG Streamer:** Provides a local web-view (default `localhost:8080`) that overlays bounding boxes on the frames. This allows "headless" edge devices to be debugged from any browser.
*   **JSON API:** Streams results via WebSockets for integration with industrial PLCs or web apps.

---

## 4. Data Flow: The Generative Pipeline

For VLMs (Florence-2, Moondream), the data flow is auto-regressive:

1.  **Vision Encoding (Once per frame):**
    *   The image passes through the Vision Transformer (ViT).
    *   Resulting "Image Embeddings" are stored in the C++ Memory Arena.
2.  **Text Generation (Loop):**
    *   **First Step:** Prompt + Image Embeddings -> First Token.
    *   **Subsequent Steps:** Token + KV-Cache -> Next Token.
    *   *Optimization:* The Vision Encoder is skipped until the next video frame is processed.

---

## 5. Memory Management Strategy (8GB Constraint)

### 5.1 KV-Cache Management
VLMs consume RAM as the text output grows. V-Core enforces a `max_tokens` limit (default 512) to prevent "Memory Creep" on 8GB machines.

### 5.2 Zero-Copy Tensor Sharing
Instead of copying pixels from Go to C++:
1.  Go allocates a `byte[]` slice via `C.malloc`.
2.  FFmpeg decodes directly into this memory.
3.  `onnxruntime` treats this memory as an External Tensor.
4.  Total copies from Camera to GPU: **0**.

### 5.3 Weight Mapping
Models are loaded using `mmap` (via ONNX Runtime Session Options). This allows the OS to swap weights out of the 8GB RAM when the system is under pressure, preventing a hard crash (OOM).

---

## 6. Interface Design

### 6.1 The C-ABI Bridge
To ensure Go’s Garbage Collector doesn't conflict with C++ memory, we use a handle-based system:
```cpp
// vcore_bridge.h
typedef int32_t engine_handle;

extern "C" {
    engine_handle vcore_create(const char* model_path, const char* hardware_provider);
    // Returns JSON string of predictions
    const char* vcore_process_frame(engine_handle h, uint8_t* data, int width, int height);
    void vcore_destroy(engine_handle h);
}
```

### 6.2 CLI Usage
```bash
# Industrial mode: Run on RTSP stream, output JSON to stdout, and host a preview
vcore run florence2 --input "rtsp://camera_01" --serve --preview
```

---

## 7. Hardware Abstraction Layer (HAL)

V-Core uses specialized builds to map hardware capabilities:

| Component | macOS (Silicon) | Linux (NVIDIA) | Linux (Generic) |
| :--- | :--- | :--- | :--- |
| **Backend** | CoreML / Metal | TensorRT / CUDA | OpenVINO / CPU |
| **VLM Logic** | ORT-GenAI (Metal) | ORT-GenAI (CUDA) | ORT-GenAI (CPU) |
| **Video Accel** | VideoToolbox | NVDEC / CUVID | VAAPI / Software |

---

## 8. Reliability & Self-Healing

1.  **Decoder Reset:** If `vcore_process_frame` returns a `RECOVERY_REQUIRED` code, the Go layer flushes the Ring Buffer and re-initializes the C++ handle.
2.  **Thermal Management:** Go monitors thermal pressure via `/sys/class/thermal` (Linux) or `sysctl` (Mac). If the device exceeds 80°C, V-Core introduces an adaptive `wait_ms` between frames to reduce duty cycle.

---

## 9. Deployment Direction: Phase 1 Focus

1.  **VLM De-risking:** Prioritize the integration of `onnxruntime-genai` with Florence-2. This is the hardest technical hurdle.
2.  **The "Headless" Preview:** Develop the MJPEG streamer early. It will be the primary tool for testing industrial deployments where no monitor is attached.
3.  **Static Linking:** Ensure the macOS build is a single `vcore` binary that can run on a "Clean Install" without Brew or Python.

---

## 10. Conclusion
By utilizing `onnxruntime-genai` and a Go-based watchdog, V-Core moves from a "CV Utility" to an "Industrial Infrastructure Component." The design balances the extreme performance of C++ with the safety and connectivity of Go, all while respecting the 8GB RAM limitations of modern edge hardware.