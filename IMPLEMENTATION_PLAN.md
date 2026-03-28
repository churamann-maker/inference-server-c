# Local Inference Server — Implementation Plan

## Context

FitOS currently uses AWS Bedrock Claude Vision (via `fitos-meal-analyzer` Lambda) to analyze meal photos and return macro nutritional data. This project builds a local inference server on an M4 Mac Mini that:

1. Runs **Moondream2** (GGUF format) for vision-based food identification on Apple Silicon (Metal GPU)
2. Uses **PGVector RAG** with USDA nutrition data for accurate macro grounding
3. Supports **LoRA adapters** loaded at inference time (trained separately in Python)
4. Collects **DPO feedback** (accept/reject pairs) for continuous improvement
5. Serves a **REST API** that the web frontend calls directly (replacing the Bedrock Lambda path)

The project is also a vehicle for learning **C** and **Go** — concepts are explained inline as we build. The developer is an experienced Java enterprise engineer.

---

## Architecture

```
┌────────────────────────────────────────────────────────────┐
│  Go HTTP Server (REST API, auth, orchestration)            │
│    POST /api/v1/analyze    — meal photo → MealAnalysis JSON│
│    POST /api/v1/feedback   — DPO preference pairs          │
│    POST /api/v1/reload-lora— hot-swap LoRA adapter         │
│    GET  /api/v1/health     — liveness check                │
│                                                            │
│  ┌──────────┐   cgo bridge   ┌───────────────────────┐     │
│  │ Go layer │ ◄────────────► │ C inference engine     │     │
│  │          │                │  • GGUF model loading  │     │
│  │ RAG query│                │  • Metal GPU dispatch  │     │
│  │ (pgx)   │                │  • Vision preprocessing│     │
│  └────┬─────┘                │  • LoRA hot-reload     │     │
│       │                      │  • Arena memory mgmt   │     │
│       ▼                      └───────────────────────┘     │
│  PostgreSQL + pgvector                                      │
│  (USDA nutrition data + DPO feedback pairs)                │
└────────────────────────────────────────────────────────────┘
```

### Key Design Decisions

**Wrap llama.cpp, don't rewrite it.** llama.cpp already handles GGUF parsing, Metal acceleration, KV cache, and Moondream2 vision support. Writing a GGUF parser + Metal compute pipeline from scratch would take months. Instead, we link llama.cpp as a static library and write original C for: vision preprocessing, LoRA hot-reload with concurrency control, arena memory management, and the cgo bridge. This gives ~2,000-3,000 lines of original C — plenty for deep learning.

**RAG instead of trusting model macros directly.** Moondream2 is 1.86B params — it identifies foods well but hallucinates calorie/macro numbers. The model identifies **what** foods are present and estimates **portions**. PGVector + USDA provides **ground-truth macros per 100g**. Go combines them.

**cgo for C-Go interop.** Zero-copy image pass-through (no serialization overhead). The latency budget is tight — local inference should target sub-3s. Every millisecond matters.

---

## Directory Structure

```
inference-server-c/
├── Makefile                      # Top-level: builds C lib → Go binary
├── go.mod / go.sum
├── docker-compose.yml            # PostgreSQL 16 + pgvector
│
├── engine/                       # C inference engine → libfitos_engine.a
│   ├── CMakeLists.txt
│   ├── include/
│   │   └── fitos_engine.h        # Public C API (consumed by cgo)
│   ├── src/
│   │   ├── engine.c              # Lifecycle: init/shutdown, llama.cpp model load
│   │   ├── vision.c              # Image decode (stb_image), SigLIP preprocessing
│   │   ├── lora.c                # LoRA load/hot-swap with pthread rwlock
│   │   ├── inference.c           # Vision encode → text decode pipeline
│   │   └── memory.c              # Arena allocator (request-scoped alloc)
│   ├── third_party/
│   │   └── llama.cpp/            # Git submodule (pinned release tag)
│   └── tests/
│       ├── test_vision.c
│       ├── test_lora.c
│       └── test_memory.c
│
├── server/                       # Go HTTP server
│   ├── main.go                   # Entry point, graceful shutdown
│   ├── config.go                 # Config struct (model paths, PG conn, port)
│   ├── handlers/
│   │   ├── analyze.go            # POST /api/v1/analyze
│   │   ├── health.go             # GET /api/v1/health
│   │   ├── feedback.go           # POST /api/v1/feedback
│   │   └── reload.go             # POST /api/v1/reload-lora
│   ├── middleware/
│   │   ├── auth.go               # Cognito JWT validation
│   │   ├── ratelimit.go          # Per-user token bucket
│   │   └── logging.go            # Structured request logging
│   ├── bridge/
│   │   └── engine.go             # cgo wrappers for fitos_engine.h
│   ├── rag/
│   │   └── pgvector.go           # PGVector query (embed food name → USDA lookup)
│   └── types/
│       └── meal.go               # MealAnalysis structs (matches frontend schema)
│
├── rag/
│   ├── schema.sql                # PG tables: usda_foods + dpo_feedback
│   ├── seed/                     # USDA FoodData Central dumps
│   └── scripts/
│       └── seed_pgvector.py      # Chunk + embed + insert USDA data
│
├── dpo/
│   ├── train_lora.py             # DPO fine-tune → LoRA adapter
│   ├── export_gguf_lora.py       # Export adapter to GGUF format
│   └── requirements.txt
│
└── models/                       # .gitignore'd
    ├── moondream2-q4_k_m.gguf
    └── adapters/
        └── nutrition-v1.gguf
```

---

## C Engine Public API

`engine/include/fitos_engine.h` — the contract between C and Go.

```c
typedef struct fitos_engine fitos_engine_t;  // opaque handle (Java analogy: interface ref)

typedef struct {
    const char *model_path;           // Path to .gguf model file
    const char *lora_adapter_path;    // NULL = no adapter
    int         n_gpu_layers;         // -1 = all layers on Metal GPU
    int         n_threads;            // CPU threads for non-GPU ops
    int         context_size;         // KV cache context window (tokens)
} fitos_engine_config_t;

// Lifecycle — returns NULL on failure (C has no exceptions; error = return value)
fitos_engine_t *fitos_engine_init(const fitos_engine_config_t *config);
void            fitos_engine_free(fitos_engine_t *engine);

// Inference — image bytes in, text out (caller-allocated buffer)
// Java analogy: byte[] in, String out — but caller must allocate the output buffer
int fitos_engine_analyze_image(
    fitos_engine_t *engine,
    const uint8_t  *image_data, size_t image_len,   // pointer + length (C arrays have no .length)
    const char     *prompt,
    char           *out_text, size_t *out_len        // out-parameter pattern
);

// LoRA hot-reload — thread-safe (pthread rwlock), drains in-flight requests
int fitos_engine_reload_lora(fitos_engine_t *engine, const char *lora_path);

// Text embedding (for RAG queries)
int fitos_engine_embed_text(
    fitos_engine_t *engine,
    const char *text,
    float *out_embedding, size_t *out_dims
);

// Error codes
#define FITOS_OK                   0
#define FITOS_ERR_MODEL_LOAD      -1
#define FITOS_ERR_IMAGE_DECODE    -2
#define FITOS_ERR_INFERENCE       -3
#define FITOS_ERR_BUFFER_TOO_SMALL -4
#define FITOS_ERR_LORA_LOAD       -5
```

### C Concepts for Java Developers

| C Pattern | Java Equivalent | Why It Exists |
|-----------|----------------|---------------|
| `typedef struct fitos_engine fitos_engine_t` (opaque pointer) | Coding to an interface — caller never sees internals | C's version of encapsulation |
| `const uint8_t *data, size_t len` (pointer + length pair) | `byte[]` (carries `.length`) | C pointers have no length info — must pass explicitly |
| `char *out_text, size_t *out_len` (out-parameters) | Return a `String` | C has no multiple return values or tuples |
| Return codes (0 = success, negative = error) | Throwing exceptions | C has no exceptions — errors are return values |
| `malloc`/`free` | `new` + garbage collector | C has no GC — you manage every byte |

---

## Memory Management: Arena Allocator

`engine/src/memory.c` — request-scoped allocation.

```c
typedef struct {
    uint8_t *base;      // start of pre-allocated slab
    size_t   capacity;  // total slab size
    size_t   offset;    // current bump pointer
} fitos_arena_t;

fitos_arena_t *fitos_arena_create(size_t capacity);   // malloc the slab once
void          *fitos_arena_alloc(fitos_arena_t *, size_t size, size_t align);  // bump-allocate
void           fitos_arena_reset(fitos_arena_t *);     // reset offset to 0 (instant "free all")
void           fitos_arena_destroy(fitos_arena_t *);   // free the slab itself
```

**Why:** Each meal analysis allocates temp buffers for decoded pixels (~3MB), patch embeddings, and output tokens. Arena = allocate freely during request, call `reset()` once when done. Zero memory leaks by construction.

---

## LoRA Hot-Reload with Concurrency Control

`engine/src/lora.c` — pthread read-write lock.

```c
// Java analogy: ReadWriteLock from java.util.concurrent
// Multiple inference threads hold read lock (concurrent).
// Reload acquires write lock (exclusive) — blocks until all readers finish.

typedef struct {
    pthread_rwlock_t lock;
    struct llama_model *model;
    struct llama_lora_adapter *adapter;
    char current_adapter_path[4096];
} fitos_lora_state_t;

int  fitos_lora_acquire_read(fitos_lora_state_t *state);   // before inference
void fitos_lora_release_read(fitos_lora_state_t *state);   // after inference
int  fitos_lora_swap(fitos_lora_state_t *state, const char *new_path);  // hot-reload
```

---

## Go REST API Endpoints

| Method | Path | Purpose | Auth |
|--------|------|---------|------|
| `POST` | `/api/v1/analyze` | Meal photo → MealAnalysis JSON | Cognito JWT |
| `GET` | `/api/v1/health` | Liveness (model loaded, PG connected) | None |
| `POST` | `/api/v1/feedback` | Submit DPO preference pair | Cognito JWT |
| `POST` | `/api/v1/reload-lora` | Hot-reload LoRA adapter | Admin API key |

### Analysis Flow

1. Frontend sends compressed JPEG (same client-side compression as today)
2. Go receives image via `multipart/form-data`
3. Pass image bytes + prompt to C engine via cgo bridge
4. C engine: decode → SigLIP preprocess → vision encode → text decode
5. Model outputs food item names + portion estimates as JSON
6. For each item: embed name → PGVector nearest USDA match → macros per 100g
7. Combine portion estimates + USDA macros → final `MealAnalysis` JSON
8. Return to frontend (**same JSON schema as Bedrock response**)

### Response Schema (matches existing frontend contract)

```go
type MealAnalysisItem struct {
    Name              string  `json:"name"`
    EstimatedCalories int     `json:"estimatedCalories"`
    ProteinG          float64 `json:"proteinG"`
    CarbG             float64 `json:"carbG"`
    FatG              float64 `json:"fatG"`
}

type MealAnalysis struct {
    Description           string             `json:"description"`
    Items                 []MealAnalysisItem `json:"items"`
    TotalCalories         int                `json:"totalCalories"`
    TotalProteinG         float64            `json:"totalProteinG"`
    TotalCarbG            float64            `json:"totalCarbG"`
    TotalFatG             float64            `json:"totalFatG"`
    AnalysisAttemptNumber int                `json:"analysisAttemptNumber,omitempty"`
    MaxAnalysisAttempts   int                `json:"maxAnalysisAttempts,omitempty"`
    CanRetryWithContext   bool               `json:"canRetryWithContext,omitempty"`
}
```

---

## PGVector RAG Pipeline

### PostgreSQL Schema (`rag/schema.sql`)

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE usda_foods (
    id                  SERIAL PRIMARY KEY,
    fdc_id              INTEGER UNIQUE NOT NULL,
    description         TEXT NOT NULL,
    category            TEXT,
    calories_per_100g   REAL NOT NULL,
    protein_per_100g    REAL NOT NULL,
    carb_per_100g       REAL NOT NULL,
    fat_per_100g        REAL NOT NULL,
    fiber_per_100g      REAL DEFAULT 0,
    sugar_per_100g      REAL DEFAULT 0,
    embedding           vector(384) NOT NULL
);

CREATE INDEX ON usda_foods USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

CREATE TABLE dpo_feedback (
    id              SERIAL PRIMARY KEY,
    user_id         TEXT NOT NULL,
    image_s3_key    TEXT,
    accepted_json   JSONB NOT NULL,
    rejected_json   JSONB,
    user_context    TEXT,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);
```

### RAG Query Flow

```
Photo → C engine → ["grilled chicken breast", "brown rice", "steamed broccoli"]
  → For each item:
      embed name (sentence-transformers, 384-dim)
      SELECT * FROM usda_foods ORDER BY embedding <=> $1 LIMIT 3
      pick best match (similarity > 0.7)
      per-item macros = portion_grams × (macros_per_100g / 100)
  → Assemble MealAnalysis JSON
```

Seeding: USDA FoodData Central Foundation Foods (~2,500 entries) embedded with `all-MiniLM-L6-v2` via `rag/scripts/seed_pgvector.py`.

---

## DPO Feedback Loop

1. **Collect:** `POST /api/v1/feedback` stores accept/reject pairs in `dpo_feedback` table
2. **Train:** `dpo/train_lora.py` runs periodically (weekly or 50+ pairs) using Hugging Face TRL
3. **Export:** `dpo/export_gguf_lora.py` converts adapter to GGUF format
4. **Reload:** `POST /api/v1/reload-lora` tells C engine to hot-swap the adapter (pthread rwlock)

---

## Frontend Integration

Minimal changes — response JSON schema is **identical** to Bedrock.

### Files to Modify

| File | Change |
|------|--------|
| `fitness-app-web/src/api/client.ts` | Add `analyzeImageLocal(blob, context?)` — POSTs to local server |
| `fitness-app-web/src/screens/LogMealScreen.tsx` | Replace S3 upload + AppSync call (lines 89-107) with `analyzeImageLocal()` |
| `fitness-app-web/.env` | Add `VITE_INFERENCE_SERVER_URL=http://<mac-mini-ip>:8080` |

Bedrock path remains as fallback when local server is unreachable.

---

## Build Phases

### Phase 1: Hello World C+Go Toolchain
**Goal:** C static library compiles, cgo bridge works, Go server returns hardcoded JSON.

- Scaffold directory structure
- `fitos_engine.h` with a single echo function
- `engine.c` implements it (copies input → output)
- `bridge/engine.go` calls it via cgo
- `main.go` + `handlers/health.go` with Go `net/http`
- `Makefile` + `CMakeLists.txt`
- **Gate:** `curl localhost:8080/api/v1/health` returns 200

### Phase 2: llama.cpp + Model Loading
**Goal:** Load Moondream2 GGUF on Metal, run text-only inference.

- Add llama.cpp as git submodule (pinned release tag)
- `engine.c`: `fitos_engine_init` → `llama_load_model_from_file()` with Metal layers
- `inference.c`: text-only completion
- `memory.c`: arena allocator
- **Gate:** Model loads in ~2s, text completion works, Metal GPU visible in Activity Monitor

### Phase 3: Vision Pipeline
**Goal:** Analyze a meal photo end-to-end (food identification).

- `vision.c`: stb_image decode → resize 378x378 → SigLIP normalization
- Integrate llama.cpp's llava vision encoding
- Wire into Go: `POST /api/v1/analyze` accepts multipart image
- Dietitian prompt tuned for Moondream2's output style
- **Gate:** Upload chicken+rice photo → get JSON list of identified foods with portions

### Phase 4: PGVector RAG
**Goal:** Ground model output in USDA nutrition data for accurate macros.

- `docker-compose.yml` for PostgreSQL + pgvector
- `rag/schema.sql` + `seed_pgvector.py`
- `server/rag/pgvector.go`: embed food name → nearest USDA match → macros
- Combine model portions + USDA macros → final `MealAnalysis` JSON
- **Gate:** Analyze meal photo → get MealAnalysis with USDA-grounded macros

### Phase 5: LoRA + DPO Feedback
**Goal:** Load LoRA adapters, collect user preference data.

- `lora.c`: LoRA loading via llama.cpp API, pthread rwlock for hot-swap
- `handlers/reload.go` + `handlers/feedback.go`
- `dpo/train_lora.py` (Hugging Face TRL + DPO loss)
- **Gate:** LoRA loads and affects output. Feedback stored. Hot-reload without restart.

### Phase 6: Frontend Integration + Auth
**Goal:** Web app calls local server instead of Bedrock.

- `middleware/auth.go`: Cognito JWT validation (JWKS endpoint)
- `middleware/ratelimit.go`: per-user token bucket
- Modify `client.ts` + `LogMealScreen.tsx`
- Fallback to Bedrock if local server unreachable
- **Gate:** Full meal analysis flow, sub-3s latency

---

## Verification

| Phase | Test |
|-------|------|
| 1 | `make all && curl localhost:8080/api/v1/health` → 200 |
| 2 | Text prompt → coherent completion, Metal GPU active |
| 3 | `curl -F "image=@test.jpg" localhost:8080/api/v1/analyze` → food items JSON |
| 4 | Compare macro accuracy vs Bedrock on 20 test photos |
| 5 | Train toy LoRA, reload, verify output changes |
| 6 | Sign into web app, take photo, verify local analysis populates macros |
| C unit tests | `make test-c` (CTest) |
| Go unit tests | `make test-go` (`go test ./server/...`) |

---

## Risks & Mitigations

| Risk | Mitigation |
|------|-----------|
| Moondream2 food ID accuracy vs Sonnet | RAG grounds macros in USDA data; DPO improves over time |
| cgo + llama.cpp + Metal linking complexity | CMake handles C/C++; pin llama.cpp to specific release |
| Single GPU concurrent requests | Go semaphore (buffered channel) limits to 1-2 concurrent inferences |
| LoRA GGUF format compatibility | Pin llama.cpp + Python export versions together |
| Embedding dimension mismatch | Pick one approach (sentence-transformers 384-dim) and stick with it |

---

## Critical Source Files (Existing Codebase)

| File | Relevance |
|------|-----------|
| `fitness-app-backend/lambdas/meal-analyzer/handler.ts` | Current Bedrock vision prompt + JSON parsing to replicate |
| `fitness-app-web/src/api/client.ts` (lines 136-156) | `MealAnalysis` interface — exact JSON contract to match |
| `fitness-app-web/src/screens/LogMealScreen.tsx` (lines 89-107) | Frontend call site to modify |
| `fitness-app-web/src/utils/image.ts` | Client-side compression (stays unchanged) |
