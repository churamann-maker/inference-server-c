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

### Phase 2: llama.cpp + Model Loading — COMPLETE (2026-03-28)

**Gate passed:** Model loads on CPU, text completion works via `POST /api/v1/complete`.

**Quiz passed:** Developer quizzed on C concepts (struct composition, goto cleanup pattern, linking C/C++, model loading lifecycle, autoregressive inference loop, tokenization, KV cache, sampler chains) and Go concepts (Complete bridge method, CBytes vs CString). Arena allocator concepts covered (bump allocation, alignment, single-malloc optimization).

**Files created/modified:**
| File | Purpose |
|------|---------|
| `engine/src/engine.c` | Model loading via llama.cpp, text completion with autoregressive loop |
| `engine/src/memory.c` | Arena allocator — bump allocation with alignment |
| `engine/include/fitos_memory.h` | Arena public API header |
| `engine/CMakeLists.txt` | llama.cpp subproject + linking |
| `server/bridge/engine.go` | Added Complete() bridge method |
| `server/handlers/complete.go` | `POST /api/v1/complete` endpoint |
| `server/main.go` | Added complete route, model path from env var |
| `Makefile` | llama.cpp link flags (-lllama -lggml -lstdc++) |
| `engine/third_party/llama.cpp/` | Git submodule (pinned release) |

### Phase 3: Vision Pipeline — COMPLETE (2026-03-29)

**Gate:** `curl -F "image=@test.jpg" localhost:8080/api/v1/analyze` → model identifies foods (requires vision model + mmproj files).

**Key design decision:** Instead of writing a separate `vision.c` with stb_image, we use llama.cpp's `mtmd` (multimodal) library which already handles image decoding (stb_image embedded), preprocessing (SigLIP normalization, resizing), and vision encoding. This gives us the full pipeline with less code and better compatibility.

**Files created/modified:**
| File | Purpose |
|------|---------|
| `engine/include/fitos_engine.h` | Added `mmproj_path` to config struct, updated analyze_image docs |
| `engine/src/engine.c` | Added mtmd_context to engine, mtmd init/free, real analyze_image implementation |
| `engine/CMakeLists.txt` | Added mtmd subdirectory, include paths, link flags |
| `server/bridge/engine.go` | Added AnalyzeImage() method, updated NewEngine to accept mmproj path |
| `server/handlers/analyze.go` | `POST /api/v1/analyze` — multipart image upload, dietitian prompt |
| `server/main.go` | Added analyze route, FITOS_MMPROJ_PATH env var |
| `Makefile` | Added mtmd link flags, mtmd include paths |

**C concepts introduced:**
- Conditional initialization (mtmd_ctx may be NULL if no mmproj)
- C library composition (mtmd wraps clip/stb_image, we wrap mtmd)
- Expanded goto cleanup ladder (7 rungs: mtmd → arena → sampler → ctx → model → engine)
- Opaque pointer chains (engine → mtmd_context → clip_ctx → ggml tensors)

**Go concepts introduced:**
- C.CBytes for []byte → C heap copy (vs CString for strings)
- Conditional C string allocation (nil for absent optional params)
- Multipart form parsing (r.ParseMultipartForm, r.FormFile)
- io.ReadAll for file upload to []byte

**Environment notes:**
- Vision requires two model files: text model GGUF + mmproj GGUF
- Set `FITOS_MODEL_PATH` and `FITOS_MMPROJ_PATH` environment variables
- Without mmproj, engine runs in text-only mode (Phase 2 behavior preserved)

### Phase 4: PGVector RAG — COMPLETE (2026-03-29)

**Gate passed:** Meal photo → model identifies foods → RAG matches USDA entries → MealAnalysis JSON with real calories/protein/carb/fat values returned.

**Architecture:**
```
Photo → Moondream2 → "grilled chicken, broccoli, corn"
  → for each food:
      embed name (all-MiniLM-L6-v2, 384-dim) via Python sidecar
      → pgvector: SELECT closest USDA match
      → scale macros by estimated portion
  → return MealAnalysis JSON with USDA-grounded macros
```

**Files created:**
| File | Purpose |
|------|---------|
| `docker-compose.yml` | PostgreSQL 16 + pgvector container |
| `rag/schema.sql` | `usda_foods` table with vector(384), IVFFlat index, `dpo_feedback` table |
| `rag/scripts/seed_pgvector.py` | Downloads USDA FoodData Central, embeds with all-MiniLM-L6-v2, inserts into pgvector |
| `rag/scripts/embed_server.py` | Lightweight HTTP embedding sidecar (POST /embed → 384-dim vector) |
| `rag/scripts/requirements.txt` | Python deps: sentence-transformers, psycopg2-binary, requests |
| `server/rag/pgvector.go` | Go RAG client: embed food name → pgvector query → USDA macros |
| `server/handlers/analyze.go` | Updated: parse model output, RAG grounding, assemble MealAnalysis |
| `server/main.go` | RAG client init (graceful degradation if DB unavailable) |

**Go concepts introduced:**
- pgx PostgreSQL driver (connection, parameterized queries, row scanning)
- context.Context for cancellation/timeouts (r.Context() from HTTP requests)
- HTTP client for calling the Python embedding sidecar
- Graceful degradation pattern (RAG client may be nil)
- Text parsing with regexp and string splitting

**Database:**
- 97 USDA Foundation Foods with embeddings
- IVFFlat index for approximate nearest-neighbor search
- Cosine similarity via `<=>` operator

**Known limitations:**
- Model output parsing is fragile — Moondream2 doesn't reliably produce structured lists
- The embedding sidecar is a separate Python process (could be eliminated with Go ONNX runtime)
- Only 97 foods in Foundation Foods dataset — could expand with SR Legacy (~8,000 foods)
- Portion estimation is model's best guess — not calibrated

### Phase 5: LoRA + DPO Feedback — COMPLETE (2026-03-29)

**Gate passed:** LoRA reload endpoint works (load/remove/error cases). Feedback stored in PostgreSQL. Hot-reload drains in-flight requests via pthread rwlock. Full DPO training pipeline scaffolded.

**Files created/modified:**
| File | Purpose |
|------|---------|
| `engine/include/fitos_lora.h` | LoRA state struct with pthread_rwlock_t, acquire/release/swap API |
| `engine/src/lora.c` | pthread rwlock implementation, atomic adapter swap, load/free |
| `engine/src/engine.c` | Integrated lora_state, read locks around inference, goto cleanup pattern |
| `engine/CMakeLists.txt` | Added lora.c to build |
| `server/bridge/engine.go` | Added ReloadLoRA() bridge method |
| `server/handlers/reload.go` | `POST /api/v1/reload-lora` — hot-swap LoRA adapter |
| `server/handlers/feedback.go` | `POST /api/v1/feedback` — store DPO preference pairs |
| `server/rag/pgvector.go` | Added StoreFeedback() method |
| `server/main.go` | Registered reload-lora and feedback routes |
| `dpo/train_lora.py` | DPO training with HF TRL (export data + train) |
| `dpo/export_gguf_lora.py` | Convert HF LoRA adapter to GGUF for llama.cpp |
| `dpo/requirements.txt` | Python deps for DPO training |

**C concepts introduced:**
- pthread_rwlock_t (read-write lock — multiple readers OR one writer)
- Lock acquire/release discipline (every path must release, goto cleanup pattern)
- Atomic swap pattern (prepare new, swap pointer, free old)
- Deadlock risk (lock upgrade not supported — never call wrlock while holding rdlock)

**Go concepts introduced:**
- ReloadLoRA bridge (nil CString for empty path)
- json.RawMessage for passthrough JSON storage
- Service Unavailable (503) pattern when dependency is down

### Phase 6: Frontend Integration + Auth — NOT STARTED
Next session: Cognito JWT validation middleware, rate limiting, frontend client changes.
