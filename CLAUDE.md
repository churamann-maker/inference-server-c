# inference-server-c — Project Instructions

## Purpose
Local inference server for FitOS meal photo analysis. Replaces AWS Bedrock Claude Vision with Moondream2 running on Apple Silicon (Metal GPU). C engine + Go REST API.

## Learning Protocol

**MANDATORY: After completing each build phase, quiz the developer on the code written in that phase before proceeding to the next phase.** The quiz must test understanding of:
- C concepts introduced (memory management, pointers, structs, preprocessor, etc.)
- Go concepts introduced (goroutines, channels, interfaces, cgo, etc.)
- Architectural decisions and why they were made
- How the new code connects to the existing FitOS frontend

If the developer cannot pass the quiz, revisit the concepts before moving on. Do not proceed to the next phase until understanding is confirmed.

## Build Phases
1. Hello World C+Go Toolchain (C static lib + cgo bridge + Go HTTP server)
2. llama.cpp + Model Loading (Moondream2 GGUF on Metal)
3. Vision Pipeline (end-to-end meal photo → food identification)
4. PGVector RAG (USDA nutrition data grounding)
5. LoRA + DPO Feedback (adapter loading + preference collection)
6. Frontend Integration + Auth (Cognito JWT + fallback to Bedrock)

## Conventions
- C code: C17 standard, compiled with CMake
- Go code: standard library `net/http` for server, `cgo` for C interop
- Build: top-level `Makefile` orchestrates CMake (C) then `go build` (Go)
- Models directory (`models/`) is gitignored
- All teaching explanations use Java analogies (developer's primary language)

## Progress

### Phase 1: Hello World C+Go Toolchain — COMPLETE (2026-03-28)

**Gate passed:** `curl localhost:8080/api/v1/health` returns `{"status":"ok","engineEcho":"[engine] echo: health-check"}`

**Quiz passed:** Developer quizzed on C concepts (include guards, opaque pointers, malloc/memset, strncpy null termination, out-parameters, error codes vs exceptions) and Go concepts (cgo comment block, C/Go memory ownership, closures, goroutines, channels, exported/unexported). Grade: B/B+. Channels need more practice — will reinforce in Phase 6.

**Files created:**
| File | Purpose |
|------|---------|
| `engine/include/fitos_engine.h` | Public C API — opaque handle, config struct, echo/analyze/reload declarations, error codes |
| `engine/src/engine.c` | Engine lifecycle (init/free), echo implementation, stubs for analyze_image and reload_lora |
| `engine/CMakeLists.txt` | CMake build → `libfitos_engine.a` static library |
| `server/bridge/engine.go` | cgo bridge — Go wrappers for C functions with proper memory management |
| `server/handlers/health.go` | `GET /api/v1/health` — calls C echo to verify bridge, returns JSON |
| `server/types/meal.go` | `MealAnalysis` + `MealAnalysisItem` structs matching frontend contract |
| `server/main.go` | Entry point — engine init, HTTP routing, graceful shutdown with signal channel |
| `Makefile` | Top-level orchestrator: `make all` builds C engine then Go server |
| `.gitignore` | Ignores build artifacts, model files, .env |
| `IMPLEMENTATION_PLAN.md` | Full 6-phase architecture and implementation plan |

**Build tools installed:**
- CMake 3.28.3 (via apt)
- Go 1.24.2 (installed to `~/go`, not `/usr/local/go` — sudo not available)
- gcc 13.3.0 (pre-installed)

**Environment notes:**
- Go installed at `/home/nc2263/go` (GOROOT), GOPATH at `/home/nc2263/gopath`
- Must set PATH to include `$GOROOT/bin` before running `go` commands
- The Makefile handles CGO_CFLAGS and CGO_LDFLAGS automatically

### Phase 2: llama.cpp + Model Loading — NOT STARTED
Next session: add llama.cpp submodule, implement model loading on Metal, arena allocator, text-only inference.
