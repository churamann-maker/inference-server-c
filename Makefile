# ─── Makefile — Top-level build orchestrator ─────────────────────────────────
#
# === MAKEFILES FOR JAVA DEVELOPERS ===
#
# A Makefile is like a build.gradle or pom.xml but more primitive — it defines
# TARGETS (named tasks) with DEPENDENCIES and COMMANDS.
#
# Syntax:
#   target: dependency1 dependency2
#   	command1          ← MUST be indented with a TAB, not spaces!
#   	command2
#
# `make target` runs that target. `make` alone runs the first target (here: `all`).
#
# Java analogy:
#   target = Gradle task name
#   dependencies = dependsOn
#   commands = the task's doLast { } block
#
# .PHONY tells Make: "these targets aren't files — always run them."
# Without this, if a file called `clean` existed, `make clean` would
# say "clean is up to date" and do nothing.
# ─────────────────────────────────────────────────────────────────────────────

.PHONY: all engine server clean test-c test-go test

# Default target — builds everything in order
all: engine server

# ─── C ENGINE ────────────────────────────────────────────────────────────────
# Runs CMake configure + build. Produces engine/build/libfitos_engine.a
engine:
	@echo "=== Building C inference engine ==="
	@mkdir -p engine/build
	cd engine/build && cmake .. -DCMAKE_BUILD_TYPE=Release
	cd engine/build && make -j$$(nproc)
	@echo "=== C engine built: engine/build/libfitos_engine.a ==="

# ─── GO SERVER ───────────────────────────────────────────────────────────────
# Builds the Go binary with cgo enabled.
#
# CGO_ENABLED=1 — tells Go to allow cgo (calling C from Go).
#   Go can compile without cgo for pure-Go programs (cross-compilation friendly).
#   Since we link against C code, cgo must be explicitly enabled.
#
# CGO_CFLAGS — passed to the C compiler when cgo compiles the bridge.
#   -I = "include this directory when searching for .h files"
#
# CGO_LDFLAGS — passed to the linker when building the final binary.
#   -L = "search this directory for libraries"
#   -l = "link against this library" (strips lib prefix and .a suffix)
#
# go build -o bin/fitos-server ./server/
#   -o = output binary path (like mvn package producing target/app.jar)
#   ./server/ = the package to build (contains package main)
#
# Phase 3: Now also links against mtmd (multimodal) for vision support.
# The llama.cpp libraries are built into engine/build/third_party/llama.cpp/
# mtmd is built into engine/build/third_party/llama.cpp/tools/mtmd/
# -lstdc++ is needed because llama.cpp is C++ (Go's linker needs this explicitly)
# -lm = math library (used by ggml for exp, log, sqrt, etc.)
# -lpthread = POSIX threads (used by ggml for parallel tensor ops)
server: engine
	@echo "=== Building Go server ==="
	CGO_ENABLED=1 \
	CGO_CFLAGS="-I$(PWD)/engine/include -I$(PWD)/engine/third_party/llama.cpp/include -I$(PWD)/engine/third_party/llama.cpp/tools/mtmd" \
	CGO_LDFLAGS="-L$(PWD)/engine/build -lfitos_engine \
		-L$(PWD)/engine/build/third_party/llama.cpp/src -lllama \
		-L$(PWD)/engine/build/third_party/llama.cpp/ggml/src -lggml -lggml-base -lggml-cpu \
		-L$(PWD)/engine/build/third_party/llama.cpp/tools/mtmd -lmtmd \
		-lstdc++ -lm -lpthread -lgomp" \
	go build -o bin/fitos-server ./server/
	@echo "=== Go server built: bin/fitos-server ==="

# ─── TESTS ───────────────────────────────────────────────────────────────────
test-c: engine
	cd engine/build && ctest --verbose

test-go: engine
	CGO_ENABLED=1 \
	CGO_CFLAGS="-I$(PWD)/engine/include -I$(PWD)/engine/third_party/llama.cpp/include -I$(PWD)/engine/third_party/llama.cpp/tools/mtmd" \
	CGO_LDFLAGS="-L$(PWD)/engine/build -lfitos_engine \
		-L$(PWD)/engine/build/third_party/llama.cpp/src -lllama \
		-L$(PWD)/engine/build/third_party/llama.cpp/ggml/src -lggml -lggml-base -lggml-cpu \
		-L$(PWD)/engine/build/third_party/llama.cpp/tools/mtmd -lmtmd \
		-lstdc++ -lm -lpthread -lgomp" \
	go test ./server/...

test: test-c test-go

# ─── CLEANUP ─────────────────────────────────────────────────────────────────
clean:
	rm -rf engine/build bin/

# ─── RUN ─────────────────────────────────────────────────────────────────────
run: all
	./bin/fitos-server
