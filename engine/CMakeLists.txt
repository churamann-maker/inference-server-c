# ─── CMakeLists.txt — Build system for the C inference engine ─────────────────
#
# Phase 2: Now includes llama.cpp as a subdirectory and links against it.
#
# === NEW CMAKE CONCEPTS ===
#
# add_subdirectory(path) — "include this other CMake project as part of our build."
#   llama.cpp has its own CMakeLists.txt. This command tells CMake to process it
#   and make its build targets (libraries) available to us.
#   Java analogy: adding a module dependency in a multi-module Maven/Gradle project.
#
# target_link_libraries(us them) — "when linking our library, also include theirs."
#   This is how dependencies are connected. Our fitos_engine needs symbols from
#   llama (the LLM runtime) and ggml (the tensor math library).
#   Java analogy: adding a dependency in pom.xml/build.gradle.
#
# set(CACHE) — "set a variable that persists across CMake runs and can be overridden."
#   We use this to configure llama.cpp's build options (disable Metal, enable CPU, etc.)
#   without modifying llama.cpp's own CMakeLists.txt.
#   Java analogy: Maven properties (-Dproperty=value) or Gradle ext variables.
# ─────────────────────────────────────────────────────────────────────────────

cmake_minimum_required(VERSION 3.16)

# Added CXX (C++) because llama.cpp is C++
project(fitos_engine C CXX)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Warnings for OUR code only (not llama.cpp — their code has its own warnings)
# We'll apply these per-target instead of globally
# add_compile_options(-Wall -Wextra -pedantic)

# ─── llama.cpp configuration ─────────────────────────────────────────────────
#
# These CACHE variables override llama.cpp's defaults BEFORE add_subdirectory()
# processes its CMakeLists.txt. It's like passing -D flags to cmake.
#
# On this WSL Linux machine: CPU only (no Metal, no CUDA)
# On Mac Mini: set GGML_METAL=ON
#
# BUILD_SHARED_LIBS=OFF ensures llama.cpp builds static libraries (.a)
# that get bundled into our final binary. No runtime dependencies.
#
set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build static libraries")
set(GGML_METAL OFF CACHE BOOL "Disable Metal (not available on Linux)")
set(GGML_CUDA OFF CACHE BOOL "Disable CUDA (no NVIDIA GPU)")
set(GGML_ACCELERATE OFF CACHE BOOL "Disable Apple Accelerate (Linux)")
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "Skip llama.cpp tests")
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "Skip llama.cpp examples")
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "Skip llama.cpp built-in server")

# ─── Build mtmd (multimodal) tools alongside llama.cpp ───────────────────────
#
# Phase 3: We need the mtmd library for vision support.
# mtmd lives in llama.cpp/tools/mtmd/ and depends on llama + ggml.
# We must enable LLAMA_BUILD_TOOLS so that the tools/ subdirectory gets
# processed, which includes mtmd's CMakeLists.txt.
#
# LLAMA_BUILD_COMMON is required because the mtmd CLI depends on it.
# We don't use common ourselves, but CMake needs it to resolve targets.
#
set(LLAMA_BUILD_TOOLS ON CACHE BOOL "Build llama.cpp tools (includes mtmd)")
set(LLAMA_BUILD_COMMON ON CACHE BOOL "Build common lib (required by mtmd CLI)")
set(LLAMA_TOOLS_INSTALL OFF CACHE BOOL "Don't install llama.cpp tool binaries")

# ─── Include llama.cpp as a subproject ───────────────────────────────────────
#
# This processes llama.cpp's CMakeLists.txt and makes its targets available:
#   - llama (the main LLM library)
#   - ggml (tensor math library — the compute backend)
#   - mtmd (multimodal library — vision/audio encoding)
#   - common (utility functions — needed by mtmd CLI target)
#
add_subdirectory(third_party/llama.cpp)

# ─── Our static library ─────────────────────────────────────────────────────
add_library(fitos_engine STATIC
    src/engine.c
    src/memory.c
    src/lora.c
)

# Apply strict warnings only to our code, not llama.cpp
target_compile_options(fitos_engine PRIVATE -Wall -Wextra)

# ─── Include paths ───────────────────────────────────────────────────────────
target_include_directories(fitos_engine PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# llama.cpp headers — needed for #include "llama.h"
# mtmd headers — needed for #include "mtmd.h" and "mtmd-helper.h" (Phase 3)
target_include_directories(fitos_engine PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/ggml/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/tools/mtmd
)

# ─── Link against llama.cpp ──────────────────────────────────────────────────
#
# Our engine depends on llama (model loading, inference) and ggml (tensor ops).
# The linker will pull in the required symbols from these libraries.
#
# We also need the math library (-lm) and pthreads (-lpthread) which
# llama.cpp/ggml use internally on Linux.
#
# ─── Link against llama.cpp + mtmd ───────────────────────────────────────────
#
# Phase 3: Added mtmd for multimodal (vision) support.
# mtmd depends on llama + ggml internally, but we list them explicitly
# because our engine.c also calls llama.cpp functions directly.
#
target_link_libraries(fitos_engine
    llama
    ggml
    mtmd
)
