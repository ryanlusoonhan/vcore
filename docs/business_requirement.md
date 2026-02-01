# Business Requirement Document: V-Core (Vision-Core)

## 1. Project Purpose
The purpose of V-Core is to bridge the "deployment chasm" in Computer Vision (CV). While AI research has moved at light speed with models like Florence-2 and YOLOv11, the infrastructure required to run these models in production—especially on the "Edge" (factories, warehouses, drones)—remains fragmented, bloated, and expensive to maintain. 

V-Core aims to become the industry standard for **lightweight, platform-optimized, zero-dependency CV deployment**, effectively doing for Computer Vision what Ollama did for Large Language Models (LLMs).

---

## 2. Business Goals & Objectives

### 2.1 Standardizing CV Deployment
*   **Objective:** Eliminate the need for specialized "AI Infrastructure" teams for edge-based CV projects.
*   **Success Metric:** Reducing the "time-to-first-prediction" for a new developer from hours to under 60 seconds across macOS, Linux (NVIDIA), and Linux (CPU).

### 2.2 Optimizing the 8GB Edge
*   **Objective:** Enable high-performance Vision-Language Models (VLMs) and Object Detection on entry-level hardware (8GB RAM workstations, older NVIDIA cards, Apple Silicon Air models).
*   **Success Metric:** Maintaining sub-50ms latency for detection and sub-100ms for VLM token generation on base M3 hardware.

### 2.3 Industrial Reliability & "Self-Healing"
*   **Objective:** Provide a "Set and Forget" binary for industrial monitoring that can survive network fluctuations and thermal throttling.
*   **Success Metric:** Achieving 99.9% uptime for continuous RTSP stream processing without manual intervention or memory leaks.

---

## 3. Market Analysis

### 3.1 The Problem: "The Dependency Tax"
Current vision stacks require massive Docker containers (5GB+) and fragile Python environments. This "tax" leads to:
*   **Security Vulnerabilities:** Larger attack surfaces in production.
*   **Version Hell:** Conflicts between CUDA versions and PyTorch versions.
*   **Latency:** Python’s GIL and memory management overhead.

### 3.2 The Opportunity: The "Small Vision Model" (SVM) Era
Models under 2B parameters (Florence-2, Moondream, YOLOv11) are now capable of multi-tasking. V-Core capitalizes on this by providing the **standardized C++ execution engine** these models currently lack.

---

## 4. User Personas

### 4.1 The Industrial MLE (Ryan)
*   **Need:** Deploy defect detection on 50 factory lines with varying hardware.
*   **V-Core Benefit:** Platform-optimized binaries (NVIDIA/CoreML) that share the same CLI/API interface.

### 4.2 The App Developer (Sarah)
*   **Need:** Add a "Smart Scanner" or OCR feature to a desktop application without bundling a 2GB Python runtime.
*   **V-Core Benefit:** A small, statically linked binary called via simple JSON over Unix Sockets.

### 4.3 The Security/Defense Contractor
*   **Need:** Process drone footage in disconnected areas with maximum FPS-per-watt.
*   **V-Core Benefit:** C++/SIMD optimized execution on ANE/Jetson chips for maximum battery life.

---

## 5. Scope of Work

### 5.1 In-Scope (Phase 1)
*   **Platform-Optimized Distribution:** Distinct static binaries for:
    *   **macOS (Silicon):** Integrated with CoreML/Metal.
    *   **Linux (NVIDIA):** Integrated with TensorRT/CUDA.
    *   **Linux (CPU):** Integrated with OpenVINO/AVX-512.
*   **VLM Generation Loop:** Efficient C++ implementation for auto-regressive token generation (text output from images).
*   **Industrial Streaming:** Native RTSP/Webcam ingestion with hardware-accelerated decoding (VideoToolbox/NVDEC).
*   **Standardized CLI:** `vcore pull`, `vcore run`, `vcore serve`.

### 5.2 Out-of-Scope (Phase 1)
*   **Training:** V-Core is strictly an inference engine.
*   **Custom Model Architectures:** Initial support is limited to the "Top 5" Foundation SVMs.
*   **Cloud Orchestration:** V-Core is local-first; multi-node management is a future Enterprise feature.

---

## 6. Functional Business Requirements

### 6.1 Standardized Model Access
*   **Requirement:** Users must be able to pull quantized ONNX/GGUF models from a central registry with one command.
*   **Value:** Standardizes model versioning across a fleet of devices.

### 6.2 Industrial Stream Resilience
*   **Requirement:** The system must include a watchdog for RTSP streams, automatically reconnecting and re-initializing the decoder on failure.
*   **Value:** Essential for 24/7 manufacturing operations.

### 6.3 Hardware-Native Acceleration
*   **Requirement:** The engine must automatically detect and utilize the Apple Neural Engine (ANE), NVIDIA Tensor Cores, or Intel OpenVINO without user flags.
*   **Value:** Future-proofs hardware upgrades.

### 6.4 Structured JSON API
*   **Requirement:** Consistent JSON output across all model types (e.g., Detection, OCR, and Captioning).
*   **Value:** Reduces integration time for software engineers.

---

## 7. Non-Functional Business Requirements

### 7.1 Memory Discipline (The 8GB Rule)
*   **Requirement:** Peak Resident Set Size (RSS) must stay below 1.5GB for VLM inference and under 500MB for Object Detection.
*   **Value:** Prevents system swap and ensures stability on 8GB RAM devices.

### 7.2 Zero-Dependency Runtime
*   **Requirement:** The binary must run on a clean OS install with only the GPU drivers pre-installed.
*   **Value:** Dramatically simplifies DevOps and "Ship-to-Factory" workflows.

---

## 8. Strategic Risks & Mitigations

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| **VLM Complexity** | High | Use `onnxruntime-genai` as the underlying C++ backend to handle KV-caching and tokenization efficiently. |
| **Driver Fragmentation** | Medium | Distribute OS-specific static binaries rather than one universal "bloated" binary. |
| **RTSP Latency** | Medium | Implement a Zero-Copy Circular Ring Buffer to prevent memory moving bottlenecks. |
| **Model Bloat** | Medium | Strictly focus on models < 2B parameters to protect the "Edge-First" brand. |

---

## 9. Key Performance Indicators (KPIs)

1.  **Deployment Speed:** First prediction in < 60s from download.
2.  **Resource Efficiency:** 30 FPS detection on 1080p stream using < 10% CPU (on M3/NVIDIA).
3.  **Community Validation:** 1,000 GitHub stars within 90 days.
4.  **Binary Portability:** Successful execution on three distinct hardware profiles with zero Python installed.

---

## 10. Development Roadmap (The "V-Core Lean" Direction)

*   **Phase 1 (The Core):** C++ Engine + Go CLI. Focus on Florence-2 (VLM) and YOLOv11 (Detection) on macOS and Linux.
*   **Phase 2 (The Stream):** Hardened RTSP/Webcam support with MJPEG preview server for remote monitoring.
*   **Phase 3 (The Ecosystem):** "V-Core Hub" for sharing optimized quantization weights and "Task-Heads" for specific industrial use cases.

---

## 11. Conclusion
V-Core is not just a tool; it is **infrastructure for the Physical AI world**. By stripping away the Python dependency and focusing on the C++/Hardware-Native "last mile," V-Core enables businesses to finally move Computer Vision out of the laboratory and onto the factory floor, the drone, and the desktop application.