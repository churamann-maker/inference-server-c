# ─── CMakeLists.txt — Build system for the C inference engine ─────────────────
#
# === C BUILD CONCEPTS FOR JAVA DEVELOPERS ===
#
# In Java, you compile with `javac` and the JVM handles linking. In C, there are
# TWO separate steps:
#
#   1. COMPILATION: each .c file is compiled independently into an "object file" (.o)
#      The compiler only sees what's #included — it has no global view of the project.
#
#   2. LINKING: object files are combined into a final artifact:
#      - Executable (like a Java JAR with a main class)
#      - Static library (.a) — bundled into the consumer at compile time
#      - Shared library (.so/.dylib) — loaded at runtime (like a Java dependency JAR)
#
# CMake is a build GENERATOR — it doesn't compile anything itself. It generates
# platform-specific build files (Makefiles on Linux/Mac, Visual Studio projects
# on Windows) that then invoke the actual compiler (gcc/clang).
#
# Think of CMake as the equivalent of Maven's pom.xml or Gradle's build.gradle:
# it declares WHAT to build, not HOW (the platform-specific toolchain handles HOW).
#
# ─── CMake Commands Cheat Sheet ──────────────────────────────────────────────
#
# cmake_minimum_required()  — "requires Maven 3.x+" equivalent
# project()                 — "groupId + artifactId" equivalent
# set()                     — define a variable
# add_library()             — "this project produces a library" (like packaging=jar)
# target_include_directories() — "where to find header files" (like classpath)
# target_compile_options()  — compiler flags (no Java equivalent — javac has few flags)
# ─────────────────────────────────────────────────────────────────────────────

cmake_minimum_required(VERSION 3.16)

# project(<name> <languages>)
# C = we're writing C code. In Phase 2 we'll add CXX (C++) for llama.cpp.
project(fitos_engine C)

# C17 standard — like specifying Java 17 source/target compatibility.
# C has evolved: C89 → C99 → C11 → C17 → C23. Each adds features.
# C17 is the current "safe default" — modern enough, widely supported.
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)

# ─── Compiler Warnings ──────────────────────────────────────────────────────
#
# Java has @SuppressWarnings. C has the opposite philosophy: you OPT IN to warnings.
# Without these flags, the compiler is lenient and lets many bugs through silently.
#
# -Wall    = "all" common warnings (misleading name — it's not actually ALL warnings)
# -Wextra  = additional warnings beyond -Wall
# -Werror  = treat warnings AS errors — code won't compile if there are warnings
#            This is strict, but it forces clean code. Like Java's -Werror equivalent.
# -pedantic = warn about non-standard C extensions
#
# In production C codebases, these flags are standard. Writing C without warnings
# enabled is like writing Java without a linter — technically possible, practically reckless.
#
add_compile_options(-Wall -Wextra -pedantic)

# ─── Build the static library ───────────────────────────────────────────────
#
# add_library(<name> STATIC <source files>)
#
# STATIC = produce a .a file (archive of object files).
# When the Go binary links against this, the C code is COPIED INTO the Go binary.
# The final binary is self-contained — no external .so/.dylib needed at runtime.
#
# Java analogy: a "fat JAR" that bundles all dependencies inside itself.
# The alternative (SHARED) would be like a separate JAR on the classpath at runtime.
#
# For Phase 1, we only have engine.c. In later phases we'll add:
#   src/vision.c src/lora.c src/inference.c src/memory.c
#
add_library(fitos_engine STATIC
    src/engine.c
)

# ─── Header Search Path ─────────────────────────────────────────────────────
#
# target_include_directories(<target> PUBLIC <path>)
#
# Tells the compiler: "when you see #include "fitos_engine.h", look in this directory."
#
# PUBLIC = any target that links against fitos_engine ALSO gets this include path.
# This is important for cgo — when Go's C compiler processes our header, it needs
# to know where to find it.
#
# Java analogy: adding a directory to the classpath.
#
target_include_directories(fitos_engine PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# ─── Phase 2+ additions (commented out for now) ─────────────────────────────
#
# In Phase 2, we'll add:
#   add_subdirectory(third_party/llama.cpp)      # llama.cpp as a CMake subproject
#   target_link_libraries(fitos_engine llama ggml) # link against llama.cpp
#
# On macOS (M4 Mac Mini), we'll also add:
#   target_link_libraries(fitos_engine
#       "-framework Metal"
#       "-framework MetalKit"
#       "-framework Accelerate"
#       "-framework Foundation"
#   )
#
# For PGVector client:
#   find_package(PostgreSQL REQUIRED)
#   target_link_libraries(fitos_engine PostgreSQL::PostgreSQL)
