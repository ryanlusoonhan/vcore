# Technical Specification: V-Core (Vision-Core) - Revised

## 1. Technical Overview
V-Core is a cross-platform inference engine and CLI designed to run Small Vision Models (SVMs) and Vision-Language Models (VLMs). It prioritizes the **8GB RAM constraint** by utilizing hardware-native execution and zero-copy memory management.

### 1.1 Core Technology Stack
*   **CLI/Orchestrator:** Go 1.22+ (Static binary orchestration and HTTP/WebSocket management).
*   **Inference Engine:** C++20.
*   **Runtimes:** 
    *   **ONNX Runtime (ORT) 1.18+:** For deterministic models (YOLO, MobileNet).
    *   **ORT GenAI (ONNX Runtime Generate API):** For generative VLMs (Florence-2, Moondream).
*   **Video Processing:** FFmpeg 6.0 (Hardware-accelerated via VideoToolbox/NVDEC).
*   **Communication:** C-ABI (Cgo) using opaque handles to manage C++ objects within Go.
*   **Build System:** CMake + Go Build with platform-specific tags.

---

## 2. System Architecture & Distribution

### 2.1 OS-Specific Static Binary Strategy
To avoid "Dependency Hell" while maintaining performance, V-Core will be distributed as platform-targeted static binaries rather than one universal file:
*   **`vcore-darwin-arm64`:** Statically links CoreML/Metal; targets Apple Silicon.
*   **`vcore-linux-x64-cuda`:** Dynamically loads `libcuda.so` at runtime; includes TensorRT support.
*   **`vcore-linux-arm64-edge`:** Optimized for ARM NEON/OpenVINO (Jetson/Raspberry Pi).

### 2.2 The Bridge Layer (Cgo)
Go manages the high-level lifecycle, while C++ handles the tight inference loop.
*   **Handle Pattern:** Go holds a `uintptr` (handle) to the C++ Engine instance. 
*   **Frame Injection:** Go passes pointers to raw byte buffers (from FFmpeg) directly to the C++ Core to avoid double-buffering.

---

## 3. Data Structures & Memory Management

### 3.1 Generative VLM Memory (KV-Caching)
For models like Florence-2, V-Core utilizes the **KV-Cache (Key-Value Cache)** managed by `onnxruntime-genai`.
*   **Stateful Inference:** The C++ Core maintains a `Generator` object that stores previous token states in the GPU/ANE memory.
*   **Capping Context:** To stay under 8GB RAM, V-Core caps the maximum token generation to 512 tokens for industrial OCR/Captioning tasks.

### 3.2 Zero-Copy Frame Ring Buffer
```cpp
struct FramePacket {
    uint8_t* data;          
    int width, height, stride;
    int64_t timestamp;
    bool is_keyframe;
};
```
*   **Shared Memory:** Frames decoded by Go (via FFmpeg) are mapped into memory that the C++ Inference Engine can access directly without a `memcpy` operation.

---

## 4. Industrial Input Pipeline

### 4.1 Ingestion & The "Watchdog"
For industrial reliability, the Go Ingestion module implements an **RTSP Watchdog**:
*   **Liveness Probe:** If no frame is received from an RTSP stream for >3 seconds, the Go orchestrator sends a SIGTERM to the internal decoder and re-initializes the stream.
*   **Backpressure:** If the C++ Inference Thread is saturated, the Ingestor drops frames at the decoder level to ensure the system always processes the "Most Recent" frame.

### 4.2 Pre-Processing (Hardware Native)
*   **macOS:** Uses `vImage` and `Accelerate.framework` for SIMD-accelerated resizing.
*   **Linux:** Uses OpenCV-headless with optimized `cv::hal` kernels.

---

## 5. Inference Logic: SVM vs. VLM

V-Core splits inference logic into two specialized pipelines:

### 5.1 Deterministic Pipeline (SVM)
*   **Models:** YOLO, SAM, MobileNet.
*   **Logic:** Standard `Ort::Session` run.
*   **Post-Processing:** C++ implementation of Non-Maximum Suppression (NMS) and polygon simplification.

### 5.2 Generative Pipeline (VLM)
*   **Models:** Florence-2, Moondream2.
*   **Logic:** Uses `OgaGenerator` (ORT GenAI).
*   **Tokenization:** Utilizes the built-in tokenizer within `onnxruntime-genai` to ensure parity with HuggingFace transformers without external dependencies.
*   **Search Strategy:** Default to **Greedy Search** for performance on 8GB devices; **Beam Search** is disabled by default to prevent OOM.

---

## 6. CLI & Integrated Preview

### 6.1 The `--preview` Flag
Since V-Core is a CLI tool, debugging visual models is difficult. V-Core solves this via an internal **MJPEG Preview Server**:
1.  User runs `vcore run --model florence2 --input webcam:0 --preview`.
2.  Go starts a local HTTP server at `localhost:8080`.
3.  The C++ Core sends a low-res (640x480) JPEG-encoded version of the frame with bounding boxes burned in back to Go.
4.  Go streams this via `multipart/x-mixed-replace` to any browser.

### 6.2 Standardized JSON Output
Regardless of the model, the CLI outputs a unified schema to `stdout`:
```json
{
  "frame_id": 102,
  "latency_ms": 42.1,
  "task": "object_detection",
  "predictions": [
    {"label": "person", "box_2d": [100, 200, 300, 400], "score": 0.92}
  ]
}
```

---

## 7. Build & Distribution Pipeline

### 7.1 Cross-Compilation Matrix
V-Core uses a specialized build container (Dockcross) for Linux and native GitHub Actions runners for macOS.
*   **Static Linking:**
    *   `libonnxruntime.a`
    *   `libonnxruntime-genai.a`
    *   `libavcodec.a` (FFmpeg)
*   **Dynamic Linking (Lazy Loading):**
    *   `libcuda.so` (On Linux, only if NVIDIA is detected).
    *   `CoreML.framework` (On macOS).

---

## 8. Performance Targets (8GB M3 / Jetson Orin)

| Metric | SVM (YOLOv11) | VLM (Florence-2) |
| :--- | :--- | :--- |
| **Cold Start** | < 800ms | < 2.5s (Model Loading) |
| **Peak RAM** | < 600MB | < 2.2GB |
| **Throughput** | 60+ FPS | 15-20 Tokens/sec |
| **M3 Thermal** | Stable @ 65°C | Throttling Awareness @ 90°C |

---

## 9. Development Roadmap (Technical Perspective)

1.  **Phase 1 (The Core):** C++ wrapper for `onnxruntime-genai` capable of running a single image through Florence-2.
2.  **Phase 2 (The Bridge):** Cgo integration and Go CLI framework (Cobra).
3.  **Phase 3 (The Pipeline):** FFmpeg hardware-accelerated decoding and the RTSP Watchdog implementation.
4.  **Phase 4 (The UX):** MJPEG Preview server and JSON serialization optimization.
5.  **Phase 5 (The Build):** Automation of static linking for Darwin and Linux-CUDA.

---

## 10. Conclusion
By adopting `onnxruntime-genai` and a platform-specific binary strategy, V-Core bypasses the traditional complexities of C++ CV development. This technical direction ensures that V-Core is not just a research script, but a production-ready binary capable of running 24/7 on industrial edge hardware within an 8GB RAM envelope.