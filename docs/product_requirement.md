# Project Requirement Document: V-Core (Vision-Core)

**Project Codename:** V-Core  
**Vision:** The "Ollama of Computer Vision"—a standalone, high-performance engine for deploying Small Vision Models (SVMs) and VLMs on the edge with zero Python dependencies.  
**Version:** 1.1.0-Updated  

---

## 1. Executive Summary
V-Core is designed to solve the "last mile" problem of Computer Vision deployment. It replaces bloated Python-based stacks with a high-performance C++/Go hybrid engine. 

To ensure maximum performance on 8GB edge devices (like the MacBook Air M3 or Industrial Gateways), V-Core shifts away from "Universal Binaries" in favor of **OS-Specific Standalone Binaries** optimized for the host's specific acceleration hardware (CoreML, TensorRT, or OpenVINO). It abstracts the complexity of Vision-Language Models (VLMs) like Florence-2 using industry-standard GenAI runtimes to provide a seamless "one-command" vision experience.

---

## 2. Problem Statement & Target Audience
### 2.1 The Friction
1.  **Dependency Bloat:** Standard CV stacks (PyTorch/OpenCV/CUDA) often exceed 5GB and conflict with system libraries.
2.  **VLM Complexity:** Models like Florence-2 require complex auto-regressive decoding and KV-caching that are difficult to implement efficiently in C++.
3.  **Visualization Gap:** CLI-based vision tools are hard to debug without a heavy GUI (Qt/GTK) which isn't available on headless edge servers.

### 2.2 Target Audience
*   **Industrial MLEs:** Deploying defect detection on factory lines via RTSP.
*   **Edge IoT Developers:** Building smart city/home applications on ARM64 hardware.
*   **Security Engineers:** Running private, air-gapped vision analysis.

---

## 3. Functional Requirements

### 3.1 CLI Commands (The "UX")
*   `vcore pull <model>`: Fetches optimized ONNX/GenAI weights.
*   `vcore run <model> --input <source> [--preview]`: 
    *   `--preview`: Spins up a local web server (port 8080) to stream the visual output with bounding boxes rendered via MJPEG.
*   `vcore serve`: Exposes a REST/WebSocket API for integration.
*   `vcore bench`: Standardized hardware stress test (FPS/Latency/Thermal impact).

### 3.2 Advanced Vision Support
*   **VLM Generation Loop:** Full support for auto-regressive text generation (Captioning/OCR/VQA) with optimized **KV-caching** to maintain speed during long text outputs.
*   **Standardized Task Heads:** Unified JSON output for Object Detection, Segmentation, and Zero-shot Classification.
*   **Prompt-based Detection:** "Find the [text prompt]" functionality leveraging Florence-2 or OWL-ViT.

### 3.3 The Web Previewer
*   **Zero-GUI Dependency:** Instead of a desktop window, V-Core provides a lightweight internal web server.
*   **Live Stream:** A simple HTML dashboard showing:
    1.  Live video feed with overlays.
    2.  Real-time JSON output log.
    3.  Hardware telemetry (NPU load, RAM pressure).

---

## 4. Technical Architecture & Constraints

### 4.1 The Core Engine (C++20 & `onnxruntime-genai`)
*   **Decoding Logic:** Use `onnxruntime-genai` for handling VLMs. This eliminates the need to manually write tokenizer logic and KV-cache management in C++.
*   **Hardware Selection:** 
    *   **macOS:** CoreML + Metal.
    *   **Linux (NVIDIA):** TensorRT.
    *   **Generic:** OpenVINO / CPU.
*   **Binary Strategy:** Distribute as **OS-Specific Standalone Binaries**. The installer script (`curl | sh`) detects hardware and pulls the specific binary linked against the correct acceleration provider (e.g., `vcore-darwin-arm64`).

### 4.2 Video Pipeline & Ingestion
*   **RTSP Watchdog:** An internal self-healing loop. If the FFmpeg decoder enters a "Zonked" state or the stream drops, the Watchdog force-restarts the ingestion thread without crashing the main process.
*   **Zero-Copy Memory:** Use shared CPU/GPU memory pointers to ensure frames move from the decoder to the NPU/GPU with zero latency.

---

## 5. Performance Requirements (The 8GB Constraint)

*   **Memory Ceiling:** Active inference must stay under 1.5GB RSS for SVMs (YOLO) and 3GB for VLMs (Florence-2).
*   **VLM Throughput:** Florence-2 text generation must achieve >10 tokens/sec on Apple M3.
*   **Detection Latency:** < 30ms for YOLOv11 on M3/Jetson.

---

## 6. Industrial-Grade Reliability

*   **Thermal Guard:** Monitor system temperature. If the edge device hits a thermal limit, V-Core will automatically "Frame Skip" (e.g., process every 3rd frame) to allow cooling while maintaining stream connection.
*   **Error Reporting:** Standardized exit codes for:
    *   `DRIVER_MISMATCH`: Hardware exists but drivers are missing.
    *   `OOM_RISK`: System RAM is too low to load the requested model.
    *   `STREAM_TIMEOUT`: RTSP source is unreachable.

---

## 7. Model Roadmap (Phase 1)

1.  **Florence-2 (Large/Base):** The flagship multi-task model (using `onnxruntime-genai`).
2.  **YOLOv11:** For high-speed industrial detection.
3.  **Moondream2:** Ultra-lightweight conversational vision.
4.  **FastSAM:** For real-time instance segmentation.

---

## 8. Software Component Breakdown

### 8.1 Module: `vcore-cli` (Go)
*   **Responsibility:** Model registry management, CLI UX, and the **Web Preview Server**.
*   **Internal Server:** Implements a Go-based `net/http` server to stream MJPEG frames from the C++ core to the browser.

### 8.2 Module: `vcore-engine` (C++)
*   **Responsibility:** Video decoding (FFmpeg), `onnxruntime-genai` session management, and SIMD pre-processing.
*   **Interface:** Exposes a C-ABI for Go to ingest frames and receive JSON/Mask results.

---

## 9. Development Timeline & Direction

### Phase 1: The Foundation (Weeks 1-4)
*   **Milestone 1:** Research and implement `onnxruntime-genai` C++ testbed for Florence-2 text generation.
*   **Milestone 2:** Establish the Go-to-C++ Bridge using Cgo; verify zero-copy frame passing.
*   **Milestone 3:** Implement the basic `pull` and `run` commands.

### Phase 2: Industrial Hardening (Weeks 5-8)
*   **Milestone 4:** Build the **Web Previewer** (MJPEG stream) for remote visualization.
*   **Milestone 5:** Implement the **RTSP Watchdog** and thermal monitoring logic.
*   **Milestone 6:** Finalize the "OS-Specific" build pipeline (GitHub Actions) for macOS and Linux-CUDA.

### Phase 3: Community & Launch (Weeks 9-10)
*   **Milestone 7:** Public release with `curl | sh` installer.
*   **Milestone 8:** Performance Leaderboard launch.

---

## 10. Strategic Analysis: Why V-Core Wins
1.  **Lowering the Floor:** By using `onnxruntime-genai`, we inherit Microsoft's optimizations for KV-caching, making VLMs viable on 8GB RAM.
2.  **Visualization Anywhere:** The Web Previewer solves the "Headless Server" problem, making it the most developer-friendly tool for industrial CV.
3.  **Deployment Speed:** Moving from "Universal" to "OS-Specific" binaries ensures that V-Core is always hardware-native and "just works" on the first try.