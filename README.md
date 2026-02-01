# V-Core: Vision Inference Engine

V-Core is a high-performance Computer Vision inference engine designed for edge deployment on macOS Apple Silicon, Linux NVIDIA, and ARM devices. It provides zero-dependency binaries for running Vision-Language Models (VLMs) and Small Vision Models (SVMs) with hardware-native acceleration.

## Features

- **Zero Dependencies**: Single static binary with no Python, CUDA, or system dependencies
- **Hardware Acceleration**: CoreML on Apple Silicon, TensorRT on NVIDIA, OpenVINO on Intel
- **VLM Support**: Florence-2, Moondream2 with KV-caching for efficient generation
- **Memory Efficient**: <2.2GB RAM for VLM inference on 8GB devices
- **Ollama-Style CLI**: Simple, intuitive commands for model management

## Quick Start

```bash
# Build V-Core
./scripts/build.sh

# Pull a model
./bin/vcore pull florence2

# Run inference
./bin/vcore run florence2 --input image.jpg --prompt "describe"

# List available models
./bin/vcore list
```

## Architecture

V-Core uses a Go-orchestrated C++ kernel architecture:

- **Go CLI**: Command handling, model registry, HTTP server
- **C-ABI Bridge**: CGO interface for Go-to-C++ communication
- **C++ Kernel**: Inference engine using onnxruntime-genai
- **Hardware Abstraction**: CoreML/Metal on macOS, TensorRT on NVIDIA

## Project Structure

```
vcore/
├── CMakeLists.txt          # C++ build configuration
├── go.mod                  # Go module definition
├── include/                # C++ headers
│   ├── vcore_types.h       # Core type definitions
│   ├── vcore_bridge.h      # C-ABI bridge interface
│   ├── vlm_engine.h        # VLM inference engine
│   ├── model_registry.h    # Model registry
│   ├── image_utils.h       # Image processing
│   └── json_utils.h        # JSON serialization
├── src/                    # C++ implementation
│   ├── bridge/             # C-ABI bridge
│   ├── inference/          # Inference engine
│   └── utils/              # Utilities
├── cmd/vcore/              # Go CLI entry point
├── internal/               # Go internal packages
│   ├── cli/                # CLI commands
│   ├── inference/          # Go inference wrapper
│   └── registry/           # Model registry
├── third_party/            # Third-party dependencies
└── scripts/                # Build scripts
```

## Building

### Prerequisites

- macOS 14.0+ with Apple Silicon (M1/M2/M3)
- CMake 3.25+
- Go 1.22+
- Xcode Command Line Tools

### Build Steps

```bash
# Clone repository
git clone https://github.com/vcore/vcore.git
cd vcore

# Run build script
./scripts/build.sh

# Or build manually
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(sysctl -n hw.ncpu)
cd ..

# Build Go CLI
go build -o bin/vcore ./cmd/vcore
```

## Usage

### Pull a Model

```bash
vcore pull florence2          # Pull Florence-2 Base
vcore pull florence2-large    # Pull Florence-2 Large
vcore pull yolov11-nano       # Pull YOLOv11 Nano
```

### Run Inference

```bash
# Caption an image
vcore run florence2 --input image.jpg

# OCR
vcore run florence2 --input document.png --task ocr

# Visual Q&A
vcore run florence2 --input image.jpg --task vqa --prompt "What is this?"

# Output as JSON
vcore run florence2 --input image.jpg --json
```

### List Models

```bash
vcore list
```

## Supported Models

| Model | Type | Memory | Description |
|-------|------|--------|-------------|
| florence2-base | VLM | ~1.5GB | Microsoft Florence-2 Base |
| florence2-large | VLM | ~2.2GB | Microsoft Florence-2 Large |
| yolov11-nano | Detection | ~100MB | Fast object detection |
| yolov11-small | Detection | ~150MB | Balanced detection |
| moondream2 | VLM | ~800MB | Tiny VLM for edge |

## JSON Output Format

```json
{
  "frame_id": 1,
  "latency_ms": 245.30,
  "task": "caption",
  "text": "A person sitting at a desk with a laptop",
  "detections": [],
  "tokens_generated": 10,
  "tokens_per_second": 15.5,
  "error_code": 0,
  "error_message": null
}
```

## Development

### Phase 1: Foundation (Current)
- [x] Project structure and CMake build system
- [x] Go CLI skeleton with Cobra
- [x] C-ABI bridge for Go-to-C++ communication
- [x] C++ inference engine structure
- [x] CoreML execution provider integration
- [x] Model registry with HuggingFace Hub
- [x] Single image VLM inference
- [x] JSON output formatting

### Phase 2: Streaming (Planned)
- Video stream processing
- RTSP watchdog
- MJPEG preview server

### Phase 3: Production
- Multi-model serving
- REST API
- Docker containers

## License

MIT License - See LICENSE file for details

## Acknowledgments

- Microsoft Florence-2: Vision-language foundation model
- ONNX Runtime GenAI: Efficient generative AI inference
- Ultralytics YOLO: State-of-the-art object detection
