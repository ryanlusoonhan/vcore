#!/bin/bash
#
# V-Core Build Script
# Builds the C++ inference kernel and Go CLI for macOS Apple Silicon
#

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Configuration
BUILD_TYPE=${BUILD_TYPE:-Release}
BUILD_DIR=${BUILD_DIR:-build}
INSTALL_PREFIX=${INSTALL_PREFIX:-$PWD/install}
ENABLE_COREML=${ENABLE_COREML:-ON}

# Detect platform
PLATFORM=$(uname -s)
ARCH=$(uname -m)

echo -e "${GREEN}V-Core Build Script${NC}"
echo "Platform: $PLATFORM-$ARCH"
echo "Build type: $BUILD_TYPE"
echo ""

# Check for cmake
if ! command -v cmake &> /dev/null; then
    echo -e "${YELLOW}CMake not found. Installing via Homebrew...${NC}"
    if command -v brew &> /dev/null; then
        brew install cmake
    else
        echo -e "${RED}Error: CMake is required but not installed.${NC}"
        echo "Please install CMake:"
        echo "  - With Homebrew: brew install cmake"
        echo "  - Or download from: https://cmake.org/download/"
        exit 1
    fi
fi

# Create build directory
mkdir -p $BUILD_DIR
cd $BUILD_DIR

# Configure with CMake
echo -e "${YELLOW}Configuring with CMake...${NC}"
cmake .. \
    -DCMAKE_BUILD_TYPE=$BUILD_TYPE \
    -DCMAKE_INSTALL_PREFIX=$INSTALL_PREFIX \
    -DVCORE_ENABLE_COREML=$ENABLE_COREML \
    -DVCORE_STATIC_LINK=ON

# Build C++ library
echo -e "${YELLOW}Building C++ inference kernel...${NC}"
cmake --build . --parallel $(sysctl -n hw.ncpu)

# Install
echo -e "${YELLOW}Installing...${NC}"
cmake --install .

cd ..

# Build Go CLI
echo -e "${YELLOW}Building Go CLI...${NC}"

# Set CGO flags
export CGO_CFLAGS="-I$PWD/include"
export CGO_LDFLAGS="-L$BUILD_DIR -lvcore -framework Foundation -framework Accelerate"

if [ "$ENABLE_COREML" = "ON" ]; then
    export CGO_LDFLAGS="$CGO_LDFLAGS -framework CoreML -framework Metal"
fi

# Build the CLI
mkdir -p bin

# Use static library instead of shared library to avoid rpath issues
# Need to link C++ standard library for static linking
export CGO_LDFLAGS="-L$BUILD_DIR $BUILD_DIR/libvcore.a -lc++ -framework Foundation -framework Accelerate"

if [ "$ENABLE_COREML" = "ON" ]; then
    export CGO_LDFLAGS="$CGO_LDFLAGS -framework CoreML -framework Metal"
fi

go build -o bin/vcore \
    -ldflags "-s -w -X github.com/vcore/vcore/internal/cli.Version=0.1.0" \
    ./cmd/vcore

echo -e "${GREEN}Build complete!${NC}"
echo "Binary location: ./bin/vcore"
echo ""
echo "To install system-wide:"
echo "  sudo cp bin/vcore /usr/local/bin/"
