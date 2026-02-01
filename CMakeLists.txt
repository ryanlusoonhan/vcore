# V-Core: Vision Inference Engine - CMake Build System
# Phase 1: Foundation with VLM inference on macOS

cmake_minimum_required(VERSION 3.25)
project(vcore VERSION 0.1.0 LANGUAGES CXX C)

# C++20 Standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Build type defaults to Release
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Options
option(VCORE_BUILD_TESTS "Build tests" OFF)
option(VCORE_ENABLE_COREML "Enable CoreML execution provider (macOS only)" ON)
option(VCORE_STATIC_LINK "Static link dependencies" ON)

# Platform detection
if(APPLE)
    set(VCORE_PLATFORM "darwin")
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64")
        set(VCORE_ARCH "arm64")
    else()
        set(VCORE_ARCH "x86_64")
    endif()
elseif(UNIX)
    set(VCORE_PLATFORM "linux")
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
        set(VCORE_ARCH "arm64")
    else()
        set(VCORE_ARCH "x86_64")
    endif()
else()
    message(FATAL_ERROR "Unsupported platform")
endif()

message(STATUS "V-Core Platform: ${VCORE_PLATFORM}-${VCORE_ARCH}")
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")

# Compiler flags
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|AppleClang")
    add_compile_options(
        -Wall
        -Wextra
        -Wpedantic
        -Wno-unused-parameter
        -fPIC
    )
    if(CMAKE_BUILD_TYPE STREQUAL "Release")
        add_compile_options(-O3 -DNDEBUG)
    endif()
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    add_compile_options(
        -Wall
        -Wextra
        -Wpedantic
        -fPIC
    )
endif()

# macOS specific settings
if(APPLE)
    set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0")
    enable_language(OBJCXX)
    
    # Find required frameworks
    find_library(FOUNDATION_LIBRARY Foundation REQUIRED)
    find_library(ACCELERATE_LIBRARY Accelerate REQUIRED)
    
    if(VCORE_ENABLE_COREML)
        find_library(COREML_LIBRARY CoreML REQUIRED)
        find_library(METAL_LIBRARY Metal REQUIRED)
        add_compile_definitions(VCORE_ENABLE_COREML=1)
    endif()
endif()

# Find packages
find_package(PkgConfig REQUIRED)

# ONNX Runtime GenAI
# Use the library from the lib/ folder
set(ONNXRUNTIME_GENAI_ROOT "${CMAKE_SOURCE_DIR}" CACHE PATH "Path to onnxruntime-genai")
set(ONNXRUNTIME_GENAI_LIB "${CMAKE_SOURCE_DIR}/lib/libonnxruntime-genai.dylib")

# Verify the library exists
if(NOT EXISTS ${ONNXRUNTIME_GENAI_LIB})
    message(FATAL_ERROR "onnxruntime-genai library not found at ${ONNXRUNTIME_GENAI_LIB}")
endif()

message(STATUS "ONNX Runtime GenAI library: ${ONNXRUNTIME_GENAI_LIB}")

# Include directories
include_directories(
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/third_party
    ${CMAKE_SOURCE_DIR}/third_party/onnxruntime-genai/src
    ${CMAKE_SOURCE_DIR}/third_party/onnxruntime-genai/build/macOS/RelWithDebInfo/dependencies/ort/build/native/include
)

# Source files
set(VCORE_SOURCES
    src/bridge/vcore_bridge.cpp
    src/inference/vlm_engine.cpp
    src/inference/model_registry.cpp
    src/utils/image_utils.cpp
    src/utils/json_utils.cpp
    third_party/stb_image.c
)

# Header files
set(VCORE_HEADERS
    include/vcore_bridge.h
    include/vcore_types.h
    include/vlm_engine.h
    include/model_registry.h
    include/image_utils.h
    include/json_utils.h
)

# Create static library
add_library(vcore_static STATIC ${VCORE_SOURCES} ${VCORE_HEADERS})

set_target_properties(vcore_static PROPERTIES
    OUTPUT_NAME vcore
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(vcore_static PUBLIC
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

# Platform-specific link libraries
if(APPLE)
    target_link_libraries(vcore_static PUBLIC
        ${FOUNDATION_LIBRARY}
        ${ACCELERATE_LIBRARY}
        ${ONNXRUNTIME_GENAI_LIB}
        ${ONNXRUNTIME_LIB}
    )
    
    if(VCORE_ENABLE_COREML)
        target_link_libraries(vcore_static PUBLIC
            ${COREML_LIBRARY}
            ${METAL_LIBRARY}
        )
    endif()
endif()

# Create shared library for Go CGO
add_library(vcore SHARED ${VCORE_SOURCES} ${VCORE_HEADERS})

set_target_properties(vcore PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    POSITION_INDEPENDENT_CODE ON
    BUILD_RPATH "@loader_path"
    INSTALL_RPATH "@loader_path"
)

target_include_directories(vcore PUBLIC
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

if(APPLE)
    target_link_libraries(vcore PUBLIC
        ${FOUNDATION_LIBRARY}
        ${ACCELERATE_LIBRARY}
        ${ONNXRUNTIME_GENAI_LIB}
        ${ONNXRUNTIME_LIB}
    )

    if(VCORE_ENABLE_COREML)
        target_link_libraries(vcore PUBLIC
            ${COREML_LIBRARY}
            ${METAL_LIBRARY}
        )
    endif()
endif()

# ONNX Runtime Base Lib
set(ONNXRUNTIME_LIB "${CMAKE_SOURCE_DIR}/lib/libonnxruntime.dylib")

# Copy dylib files to bin directory after build
add_custom_command(TARGET vcore POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${ONNXRUNTIME_GENAI_LIB}
        ${CMAKE_SOURCE_DIR}/bin/
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${ONNXRUNTIME_LIB}
        ${CMAKE_SOURCE_DIR}/bin/
    COMMENT "Copying onnxruntime dylibs to bin directory"
)

# Build CLI testing tool
add_executable(vcore-cli cmd/vcore-cli/main.cpp)
target_link_libraries(vcore-cli PRIVATE 
    vcore_static
    ${ONNXRUNTIME_GENAI_LIB}
    ${ONNXRUNTIME_LIB}
)

# Installation
install(TARGETS vcore vcore_static vcore-cli
    RUNTIME DESTINATION bin
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

install(FILES ${VCORE_HEADERS} DESTINATION include/vcore)

# Print configuration summary
message(STATUS "")
message(STATUS "V-Core Configuration Summary:")
message(STATUS "  Version: ${PROJECT_VERSION}")
message(STATUS "  Platform: ${VCORE_PLATFORM}-${VCORE_ARCH}")
message(STATUS "  CoreML: ${VCORE_ENABLE_COREML}")
message(STATUS "  Static Link: ${VCORE_STATIC_LINK}")
message(STATUS "  Build Tests: ${VCORE_BUILD_TESTS}")
message(STATUS "")
