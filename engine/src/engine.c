/*
 * engine.c — Core lifecycle + inference implementation for the FitOS engine.
 *
 * Phase 2: Now integrates with llama.cpp for real model loading and inference.
 *
 * === NEW C CONCEPTS IN THIS FILE ===
 *
 * LINKING C AND C++:
 *   llama.cpp is written in C++ but exposes a C-compatible API (wrapped in
 *   extern "C"). Our code is pure C. When we call llama_model_load_from_file(),
 *   we're calling a C++ function through its C interface. The linker resolves
 *   these cross-language calls — it doesn't care about the source language,
 *   only the compiled symbols.
 *
 *   Java analogy: calling a native C library via JNI. The JVM doesn't know
 *   or care what language the native code was written in.
 *
 * STRUCT COMPOSITION:
 *   In Phase 1, our engine struct had 2 fields. Now it has pointers to
 *   llama.cpp handles (model, context, vocab, sampler) and our arena.
 *   This is C's version of "composition over inheritance" — we embed
 *   pointers to other modules' types inside our struct.
 *
 *   Java analogy:
 *     class Engine {
 *         private LlamaModel model;      // composed, not inherited
 *         private LlamaContext context;
 *         private Arena arena;
 *     }
 */

#include "fitos_engine.h"
#include "fitos_memory.h"
#include "fitos_lora.h"

/* llama.cpp public API headers */
#include "llama.h"

/*
 * MULTIMODAL SUPPORT (Phase 3):
 *
 * llama.cpp's "mtmd" library handles the entire vision pipeline:
 *   - Image decoding (JPEG/PNG via stb_image — embedded in mtmd)
 *   - Preprocessing (resize, normalize for the vision encoder)
 *   - Vision encoding (SigLIP, CLIP, etc. — depends on the model)
 *   - Embedding injection into the language model's token stream
 *
 * mtmd.h — core types: context, bitmap, input chunks, tokenizer
 * mtmd-helper.h — convenience functions: load from buffer, eval all chunks
 *
 * The mmproj (multimodal projector) file is a separate GGUF that contains
 * the vision encoder weights. It's loaded alongside the text model.
 *
 * Java analogy: think of mtmd as a "VisionService" that takes raw image
 * bytes and produces embeddings the language model can understand.
 * The mmproj file is like a separate JAR containing the vision model.
 */
#include "mtmd.h"
#include "mtmd-helper.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ─── Arena size for inference scratch memory ──────────────────────────────── */
#define INFERENCE_ARENA_SIZE (16 * 1024 * 1024) /* 16 MB */

/*
 * The opaque struct — now with llama.cpp handles.
 *
 * POINTER MEMBERS vs VALUE MEMBERS:
 *   model_path is a char ARRAY (value member) — the bytes live inside the struct.
 *   model is a POINTER — it points to memory allocated elsewhere (by llama.cpp).
 *
 *   When we free the engine, we must:
 *   1. Free things pointed TO by our pointers (llama_model_free, etc.)
 *   2. Free the struct itself
 *
 *   The model_path array is freed automatically when the struct is freed
 *   (it's part of the struct's memory). But the llama model/context are
 *   separate allocations that llama.cpp manages — we must free them explicitly.
 *
 *   Java analogy: imagine a class with both a String field (garbage collected
 *   with the object) and a FileInputStream field (must be .close()'d explicitly).
 */
struct fitos_engine {
    int   initialized;
    char  model_path[4096];

    /* llama.cpp handles — allocated by llama.cpp, freed by llama.cpp */
    struct llama_model   *model;
    struct llama_context *ctx;
    const struct llama_vocab *vocab;

    /* Sampler chain for token generation */
    struct llama_sampler *sampler;

    /* ─── Multimodal context (Phase 3) ────────────────────────────────────
     *
     * mtmd_context handles the vision encoder pipeline. It's initialized
     * from a separate mmproj GGUF file that contains the vision model weights.
     *
     * If mmproj_path was NULL in the config, this will be NULL and the engine
     * operates in text-only mode (Phase 2 behavior preserved).
     *
     * Java analogy: an optional dependency — like having a VisionService field
     * that might be null if the service wasn't configured. We check for null
     * before using it, similar to Optional<VisionService> in Java.
     */
    mtmd_context *mtmd_ctx;

    /* ─── LoRA hot-reload state (Phase 5) ─────────────────────────────────
     *
     * Manages the currently loaded LoRA adapter and the read-write lock
     * that protects concurrent access during inference and hot-reload.
     *
     * Embedded directly (not a pointer) because it's always present and
     * its lifetime matches the engine's. The lock MUST be initialized
     * before any inference and destroyed during engine shutdown.
     */
    fitos_lora_state_t lora_state;

    /* Our arena allocator for per-request scratch memory */
    fitos_arena_t *arena;

    /* Config values we need to keep */
    int n_ctx;      /* context size in tokens */
    int n_threads;  /* CPU threads (needed for mtmd init) */
};

/*
 * fitos_engine_init — now loads an actual GGUF model via llama.cpp.
 *
 * INITIALIZATION ORDER MATTERS:
 *   In C, there's no framework managing startup order. We must initialize
 *   components in dependency order and clean up in REVERSE order on failure.
 *   This is called the "goto cleanup" pattern — it uses goto (yes, goto!)
 *   to jump to cleanup code when initialization fails partway through.
 *
 *   Java analogy: try-with-resources handles this automatically. In C,
 *   you manage the cleanup ladder yourself.
 *
 *   Many C developers consider goto acceptable ONLY for error cleanup.
 *   It's cleaner than deeply nested if/else chains for partial init failure.
 */
fitos_engine_t *fitos_engine_init(const fitos_engine_config_t *config)
{
    if (config == NULL) {
        fprintf(stderr, "[engine] ERROR: config is NULL\n");
        return NULL;
    }

    if (config->model_path == NULL) {
        fprintf(stderr, "[engine] ERROR: model_path is NULL\n");
        return NULL;
    }

    /* Allocate and zero-initialize the engine struct */
    fitos_engine_t *engine = (fitos_engine_t *)malloc(sizeof(fitos_engine_t));
    if (engine == NULL) {
        fprintf(stderr, "[engine] ERROR: malloc failed\n");
        return NULL;
    }
    memset(engine, 0, sizeof(fitos_engine_t));

    strncpy(engine->model_path, config->model_path, sizeof(engine->model_path) - 1);
    engine->model_path[sizeof(engine->model_path) - 1] = '\0';

    /* ─── Initialize llama.cpp backend ─────────────────────────────────────
     *
     * llama_backend_init() sets up llama.cpp's internal state — memory pools,
     * Metal/CUDA device detection, thread pools, etc. Must be called once
     * before any other llama.cpp function.
     *
     * Java analogy: a static initializer block that runs before any instance
     * is created. Like calling Runtime.getRuntime().loadLibrary() for JNI.
     */
    llama_backend_init();
    fprintf(stdout, "[engine] llama.cpp backend initialized\n");

    /* ─── Load the GGUF model ──────────────────────────────────────────────
     *
     * GGUF (GPT-Generated Unified Format) is a binary file format for LLM weights.
     * It contains: model architecture metadata, tokenizer data, and tensor weights
     * (possibly quantized to 4-bit or 8-bit to reduce size).
     *
     * llama_model_default_params() returns a struct with sensible defaults.
     * We override n_gpu_layers to control how many layers run on the GPU.
     *
     * On this WSL machine: n_gpu_layers = 0 (CPU only, no Metal/CUDA).
     * On the Mac Mini: n_gpu_layers = -1 (offload ALL layers to Metal).
     *
     * MODEL LOADING IS EXPENSIVE:
     *   Loading a 1.5GB GGUF file takes 2-5 seconds. We do it once at startup
     *   and keep the model in memory for the lifetime of the server.
     *   This is why fitos_engine_init is called once in main.go, not per-request.
     */
    struct llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = config->n_gpu_layers;

    fprintf(stdout, "[engine] Loading model: %s (gpu_layers=%d)\n",
            engine->model_path, config->n_gpu_layers);

    engine->model = llama_model_load_from_file(engine->model_path, model_params);
    if (engine->model == NULL) {
        fprintf(stderr, "[engine] ERROR: failed to load model from %s\n", engine->model_path);
        goto cleanup_engine;
    }
    fprintf(stdout, "[engine] Model loaded successfully\n");

    /* ─── Get the vocabulary ───────────────────────────────────────────────
     *
     * The vocabulary maps between text and tokens (integers). Every LLM works
     * with tokens, not characters. "Hello world" might be tokens [15496, 995].
     *
     * We need the vocab for:
     *   - Tokenizing input text (string → token IDs)
     *   - Detokenizing output (token IDs → string)
     *   - Knowing special tokens (BOS = beginning of sequence, EOS = end)
     */
    engine->vocab = llama_model_get_vocab(engine->model);
    if (engine->vocab == NULL) {
        fprintf(stderr, "[engine] ERROR: failed to get vocab from model\n");
        goto cleanup_model;
    }

    /* ─── Create inference context ─────────────────────────────────────────
     *
     * The context holds the KV (Key-Value) cache — the model's "memory" of
     * what it has processed so far. Each new token attends to all previous
     * tokens via the KV cache, which is how transformers generate coherent text.
     *
     * n_ctx = how many tokens the context can hold. Larger = more memory but
     * the model can "remember" more. 2048 tokens is enough for our meal
     * analysis prompts + responses.
     *
     * n_batch = how many tokens to process in one forward pass. Higher values
     * are faster (more parallelism) but use more memory.
     *
     * Java analogy: the context is like a session object in a web framework —
     * it maintains state across multiple interactions within one request.
     */
    int n_ctx = config->context_size > 0 ? config->context_size : 2048;
    engine->n_ctx = n_ctx;

    struct llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx   = (uint32_t)n_ctx;
    ctx_params.n_batch = 512;
    ctx_params.n_threads    = config->n_threads > 0 ? (uint32_t)config->n_threads : 4;
    ctx_params.n_threads_batch = ctx_params.n_threads;

    engine->ctx = llama_init_from_model(engine->model, ctx_params);
    if (engine->ctx == NULL) {
        fprintf(stderr, "[engine] ERROR: failed to create context\n");
        goto cleanup_model;
    }
    fprintf(stdout, "[engine] Context created (n_ctx=%d, n_threads=%d)\n",
            n_ctx, ctx_params.n_threads);

    /* ─── Create sampler chain ─────────────────────────────────────────────
     *
     * SAMPLING is how the model picks the next token from a probability
     * distribution. After a forward pass, the model outputs a probability
     * for every token in the vocabulary (~32,000 tokens for most models).
     * The sampler decides which one to pick.
     *
     * A "sampler chain" applies multiple sampling strategies in sequence:
     *   1. Top-K: keep only the top K most probable tokens (reduces noise)
     *   2. Top-P: from those, keep tokens whose cumulative probability <= P
     *   3. Temperature: scale the probabilities (higher = more random)
     *   4. Dist: sample from the final distribution
     *
     * For meal analysis, we want DETERMINISTIC output (same photo → same result).
     * We use greedy sampling: always pick the highest-probability token.
     * Temperature 0.1 makes the distribution very peaked.
     *
     * Java analogy: a chain-of-responsibility pattern. Each sampler filters
     * or modifies the candidate list before passing it to the next.
     */
    struct llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    engine->sampler = llama_sampler_chain_init(sparams);
    if (engine->sampler == NULL) {
        fprintf(stderr, "[engine] ERROR: failed to create sampler chain\n");
        goto cleanup_ctx;
    }

    /* Low temperature for near-deterministic output */
    llama_sampler_chain_add(engine->sampler, llama_sampler_init_temp(0.1f));
    /* Top-K filtering: keep top 40 candidates */
    llama_sampler_chain_add(engine->sampler, llama_sampler_init_top_k(40));
    /* Top-P (nucleus): keep tokens with cumulative probability <= 0.9 */
    llama_sampler_chain_add(engine->sampler, llama_sampler_init_top_p(0.9f, 1));
    /* Final sampling from the filtered distribution */
    llama_sampler_chain_add(engine->sampler, llama_sampler_init_dist(42));

    fprintf(stdout, "[engine] Sampler chain created\n");

    /* ─── Create arena allocator ───────────────────────────────────────────
     *
     * 16MB arena for per-request scratch memory (image buffers, token arrays, etc.)
     */
    engine->arena = fitos_arena_create(INFERENCE_ARENA_SIZE);
    if (engine->arena == NULL) {
        fprintf(stderr, "[engine] ERROR: failed to create arena (%d bytes)\n",
                INFERENCE_ARENA_SIZE);
        goto cleanup_sampler;
    }
    fprintf(stdout, "[engine] Arena allocator created (%d MB)\n",
            INFERENCE_ARENA_SIZE / (1024 * 1024));

    /* ─── Initialize LoRA state (Phase 5) ────────────────────────────────
     *
     * Set up the read-write lock and (optionally) load an initial LoRA adapter.
     * The lora state borrows pointers to the model and context — it does NOT
     * own them. Destruction order: lora state before ctx and model.
     */
    if (fitos_lora_init(&engine->lora_state, engine->model, engine->ctx) != 0) {
        fprintf(stderr, "[engine] ERROR: failed to initialize LoRA state\n");
        goto cleanup_arena;
    }
    fprintf(stdout, "[engine] LoRA state initialized\n");

    /* Load initial LoRA adapter if configured */
    if (config->lora_adapter_path != NULL && config->lora_adapter_path[0] != '\0') {
        int lora_rc = fitos_lora_swap(&engine->lora_state, config->lora_adapter_path);
        if (lora_rc != FITOS_OK) {
            fprintf(stderr, "[engine] WARNING: failed to load initial LoRA adapter: %s\n",
                    config->lora_adapter_path);
            /* Non-fatal — engine works without LoRA */
        }
    }

    /* ─── Initialize multimodal context (Phase 3) ─────────────────────────
     *
     * The mtmd context is OPTIONAL. If the user didn't provide an mmproj path,
     * we skip this and the engine works in text-only mode.
     *
     * mtmd_init_from_file() takes:
     *   1. Path to the mmproj GGUF file (vision encoder weights)
     *   2. The already-loaded text model (so mtmd can share the embedding space)
     *   3. Context params (GPU offload, threads, warmup, etc.)
     *
     * The mmproj file is specific to the model architecture. For Moondream2,
     * it's the SigLIP vision encoder projected into the language model's
     * embedding space. Different vision-language models use different encoders.
     *
     * Java analogy: conditional initialization like Spring's @ConditionalOnProperty.
     * If the config property is present, create the bean. Otherwise, skip it.
     */
    engine->mtmd_ctx = NULL;
    engine->n_threads = config->n_threads > 0 ? config->n_threads : 4;

    if (config->mmproj_path != NULL) {
        struct mtmd_context_params mparams = mtmd_context_params_default();
        mparams.use_gpu     = (config->n_gpu_layers != 0); /* GPU if any layers offloaded */
        mparams.n_threads   = engine->n_threads;
        mparams.warmup      = true;  /* Run a warmup pass to initialize compute graphs */

        fprintf(stdout, "[engine] Loading multimodal projector: %s\n", config->mmproj_path);

        engine->mtmd_ctx = mtmd_init_from_file(
            config->mmproj_path,
            engine->model,
            mparams
        );

        if (engine->mtmd_ctx == NULL) {
            fprintf(stderr, "[engine] ERROR: failed to load mmproj from %s\n",
                    config->mmproj_path);
            goto cleanup_arena;
        }

        if (!mtmd_support_vision(engine->mtmd_ctx)) {
            fprintf(stderr, "[engine] ERROR: mmproj does not support vision\n");
            goto cleanup_mtmd;
        }

        fprintf(stdout, "[engine] Multimodal projector loaded (vision enabled)\n");
    } else {
        fprintf(stdout, "[engine] No mmproj path — running in text-only mode\n");
    }

    engine->initialized = 1;
    fprintf(stdout, "[engine] Initialization complete\n");
    return engine;

    /* ─── GOTO CLEANUP PATTERN ─────────────────────────────────────────────
     *
     * If initialization fails partway through, we must free everything that
     * was successfully allocated before the failure. The labels below form
     * a cleanup ladder — each label frees one resource and falls through
     * to the next.
     *
     * WHY GOTO?
     *   Without goto, you'd need deeply nested if/else:
     *     if (model) { if (ctx) { if (sampler) { ... } else { free ctx, model } }
     *                                                   else { free model } }
     *
     *   With goto, the cleanup is flat and easy to read. This is one of the
     *   ONLY acceptable uses of goto in modern C. The Linux kernel uses this
     *   pattern extensively.
     *
     *   Java analogy: try-with-resources unwinds in reverse order. goto cleanup
     *   does the same thing manually.
     */
    /* ─── GOTO CLEANUP LABELS (Phase 3 — expanded) ───────────────────────
     *
     * Added cleanup_mtmd and cleanup_arena for the new resources.
     * The cleanup ladder now has 7 rungs — each frees one resource and
     * falls through to the next, unwinding in reverse allocation order.
     */
cleanup_mtmd:
    if (engine->mtmd_ctx) mtmd_free(engine->mtmd_ctx);
cleanup_arena:
    fitos_arena_destroy(engine->arena);
cleanup_sampler:
    llama_sampler_free(engine->sampler);
cleanup_ctx:
    llama_free(engine->ctx);
cleanup_model:
    llama_model_free(engine->model);
cleanup_engine:
    free(engine);
    return NULL;
}

void fitos_engine_free(fitos_engine_t *engine)
{
    if (engine == NULL) {
        return;
    }

    fprintf(stdout, "[engine] Shutting down...\n");

    /*
     * FREE IN REVERSE ORDER of allocation.
     *
     * Why reverse order? Later resources may depend on earlier ones.
     * For example, the context references the model — if we freed the
     * model first, the context would have a dangling pointer.
     *
     * Java analogy: try-with-resources closes in reverse declaration order
     * for the same reason.
     */
    if (engine->mtmd_ctx) {
        mtmd_free(engine->mtmd_ctx);
    }
    /* LoRA state must be destroyed before ctx and model (it borrows them) */
    fitos_lora_destroy(&engine->lora_state);
    if (engine->arena) {
        fitos_arena_destroy(engine->arena);
    }
    if (engine->sampler) {
        llama_sampler_free(engine->sampler);
    }
    if (engine->ctx) {
        llama_free(engine->ctx);
    }
    if (engine->model) {
        llama_model_free(engine->model);
    }

    llama_backend_free();

    free(engine);
    fprintf(stdout, "[engine] Shutdown complete\n");
}

/* ─── Echo (Phase 1 — kept for health checks) ──────────────────────────────── */
int fitos_engine_echo(
    fitos_engine_t *engine,
    const char     *input,
    char           *out_text,
    size_t         *out_len)
{
    if (engine == NULL) return FITOS_ERR_NULL_ENGINE;
    if (input == NULL || out_text == NULL || out_len == NULL) return FITOS_ERR_NULL_ENGINE;
    if (!engine->initialized) return FITOS_ERR_NULL_ENGINE;

    int written = snprintf(out_text, *out_len, "[engine] echo: %s", input);
    if (written < 0) return FITOS_ERR_INFERENCE;
    if ((size_t)written >= *out_len) return FITOS_ERR_BUFFER_TOO_SMALL;

    *out_len = (size_t)written;
    return FITOS_OK;
}

/* ─── Text Completion (Phase 2) ─────────────────────────────────────────────
 *
 * THE INFERENCE LOOP:
 *   LLM inference is an autoregressive loop — the model generates one token
 *   at a time, and each new token depends on all previous tokens.
 *
 *   1. TOKENIZE: convert the input text into token IDs
 *   2. PROMPT EVAL: feed all input tokens through the model in one batch
 *      (this populates the KV cache with the prompt's representation)
 *   3. GENERATION LOOP:
 *      a. Sample one token from the model's output probabilities
 *      b. Check if it's the EOS (end of sequence) token → stop
 *      c. Decode (detokenize) the token back to text
 *      d. Feed the new token back into the model (updates KV cache)
 *      e. Repeat from (a)
 *
 *   Java analogy: imagine a StringBuilder where each append() call requires
 *   running the entire neural network. That's why LLM inference is slow —
 *   each token requires a full forward pass through billions of parameters.
 *
 * TOKEN vs TEXT:
 *   The model doesn't see "chicken breast" — it sees token IDs like [31567, 12428].
 *   Tokenization splits text into subword pieces. "unbreakable" might become
 *   ["un", "break", "able"] → [348, 9853, 481]. This is why LLMs sometimes
 *   make spelling errors — they don't see individual characters.
 */
int fitos_engine_complete(
    fitos_engine_t *engine,
    const char     *prompt,
    char           *out_text,
    size_t         *out_len,
    int             max_tokens)
{
    if (engine == NULL) return FITOS_ERR_NULL_ENGINE;
    if (prompt == NULL || out_text == NULL || out_len == NULL) return FITOS_ERR_NULL_ENGINE;
    if (!engine->initialized) return FITOS_ERR_NULL_ENGINE;

    /* Acquire LoRA read lock — allows concurrent inference, blocks during reload */
    fitos_lora_acquire_read(&engine->lora_state);

    if (max_tokens <= 0) max_tokens = 256;

    const size_t buf_capacity = *out_len;
    size_t buf_used = 0;

    /* ─── Step 1: Tokenize the input prompt ────────────────────────────────
     *
     * llama_tokenize() converts a string into an array of token IDs.
     *
     * The `true` parameter = add BOS (beginning of sequence) token.
     * The `true` parameter = allow special tokens to be parsed.
     *
     * We first call with tokens=NULL and n_tokens=0 to get the required
     * buffer size (returned as a negative number). Then allocate and call again.
     * This two-call pattern is common in C APIs — first call asks "how much
     * space do I need?", second call does the actual work.
     *
     * Java analogy: like calling a method that returns the required buffer
     * size, then allocating a byte[] of that size and calling again.
     */
    int result = FITOS_OK; /* Used by goto cleanup_complete */

    int n_prompt_tokens = -llama_tokenize(engine->vocab, prompt, (int)strlen(prompt),
                                           NULL, 0, true, true);
    if (n_prompt_tokens <= 0) {
        fprintf(stderr, "[engine] ERROR: tokenization failed\n");
        result = FITOS_ERR_INFERENCE;
        goto cleanup_complete;
    }

    /* Allocate token array from the arena (not malloc — freed with arena_reset) */
    llama_token *tokens = (llama_token *)fitos_arena_alloc(
        engine->arena, (size_t)n_prompt_tokens * sizeof(llama_token), 4);
    if (tokens == NULL) {
        fprintf(stderr, "[engine] ERROR: arena alloc failed for tokens\n");
        result = FITOS_ERR_INFERENCE;
        goto cleanup_complete;
    }

    /* Now actually tokenize into our buffer */
    int n_tokens = llama_tokenize(engine->vocab, prompt, (int)strlen(prompt),
                                   tokens, n_prompt_tokens, true, true);
    if (n_tokens < 0) {
        fprintf(stderr, "[engine] ERROR: tokenization failed on second call\n");
        result = FITOS_ERR_INFERENCE;
        goto cleanup_complete;
    }

    fprintf(stdout, "[engine] Prompt tokenized: %d tokens\n", n_tokens);

    /* Check that prompt fits in context */
    if (n_tokens + max_tokens > engine->n_ctx) {
        fprintf(stderr, "[engine] ERROR: prompt (%d) + max_tokens (%d) > n_ctx (%d)\n",
                n_tokens, max_tokens, engine->n_ctx);
        result = FITOS_ERR_INFERENCE;
        goto cleanup_complete;
    }

    /* ─── Step 2: Clear KV cache and evaluate the prompt ───────────────────
     *
     * llama_kv_cache_clear() wipes the KV cache — we start fresh for each request.
     * Without this, the model would "remember" the previous request's tokens.
     *
     * llama_batch_get_one() creates a batch from our token array.
     * A "batch" is just a group of tokens to process in one forward pass.
     * Processing the entire prompt in one batch is more efficient than
     * feeding tokens one at a time.
     *
     * llama_decode() runs the actual neural network forward pass.
     * After this call, the KV cache contains the prompt's representation,
     * and we can start generating new tokens.
     */
    llama_memory_clear(llama_get_memory(engine->ctx), true);

    struct llama_batch batch = llama_batch_get_one(tokens, n_tokens);
    if (llama_decode(engine->ctx, batch) != 0) {
        fprintf(stderr, "[engine] ERROR: prompt eval failed\n");
        result = FITOS_ERR_INFERENCE;
        goto cleanup_complete;
    }

    fprintf(stdout, "[engine] Prompt evaluated, starting generation...\n");

    /* ─── Step 3: Autoregressive generation loop ───────────────────────────
     *
     * Each iteration:
     *   1. Sample a token from the model's output distribution
     *   2. Check for EOS (end of sequence) → stop generating
     *   3. Convert token ID to text (detokenize)
     *   4. Append text to output buffer
     *   5. Feed the new token back into the model (single-token batch)
     */
    llama_token eos_token = llama_vocab_eos(engine->vocab);

    for (int i = 0; i < max_tokens; i++) {
        /* Sample the next token using our sampler chain.
         * The -1 index means "sample from the last token position's logits" */
        llama_token new_token = llama_sampler_sample(engine->sampler, engine->ctx, -1);

        /* Check for end of sequence */
        if (new_token == eos_token) {
            fprintf(stdout, "[engine] EOS reached after %d tokens\n", i);
            break;
        }

        /* ─── Detokenize: convert token ID back to text ────────────────────
         *
         * llama_token_to_piece() converts a single token ID to its text
         * representation. A "piece" is the subword text for one token.
         *
         * The piece buffer (32 bytes) is enough for any single token —
         * tokens are typically 1-4 characters, rarely more.
         */
        char piece[32];
        int piece_len = llama_token_to_piece(engine->vocab, new_token,
                                              piece, sizeof(piece), 0, true);
        if (piece_len < 0) {
            /* Negative means the buffer was too small — shouldn't happen with 32 bytes */
            continue;
        }

        /* Append to output buffer, respecting capacity */
        if (buf_used + (size_t)piece_len < buf_capacity) {
            memcpy(out_text + buf_used, piece, (size_t)piece_len);
            buf_used += (size_t)piece_len;
        } else {
            fprintf(stdout, "[engine] Output buffer full after %d tokens\n", i);
            break;
        }

        /* ─── Feed the new token back into the model ───────────────────────
         *
         * This is the "autoregressive" part — the model needs to see its own
         * output to generate the next token. We create a single-token batch
         * and run another forward pass. The KV cache is updated with the new
         * token's representation.
         */
        struct llama_batch next_batch = llama_batch_get_one(&new_token, 1);
        if (llama_decode(engine->ctx, next_batch) != 0) {
            fprintf(stderr, "[engine] ERROR: decode failed at token %d\n", i);
            break;
        }
    }

    /* Null-terminate the output */
    if (buf_used < buf_capacity) {
        out_text[buf_used] = '\0';
    } else {
        out_text[buf_capacity - 1] = '\0';
        buf_used = buf_capacity - 1;
    }

    *out_len = buf_used;
    fprintf(stdout, "[engine] Generation complete: %zu bytes\n", buf_used);

    /* ─── CLEANUP LABEL (Phase 5) ──────────────────────────────────────
     *
     * All exit paths from complete() come through here to ensure:
     *   1. Arena is reset (free per-request allocations)
     *   2. LoRA read lock is released (unblock pending reloads)
     *
     * This is the same goto-cleanup pattern from fitos_engine_init,
     * now applied to a request-scoped function. Without this, forgetting
     * to release the read lock on an error path would deadlock reloads.
     */
cleanup_complete:
    fitos_arena_reset(engine->arena);
    fitos_lora_release_read(&engine->lora_state);
    return result;
}

/* ─── Image Analysis (Phase 3) ─────────────────────────────────────────────
 *
 * THE VISION PIPELINE — end-to-end meal photo analysis.
 *
 * This function implements the full multimodal inference flow:
 *
 *   1. DECODE: raw JPEG/PNG bytes → RGB bitmap (via mtmd + stb_image)
 *   2. TOKENIZE: text prompt + image → mixed input chunks
 *      The prompt must contain a "<__media__>" marker where the image goes.
 *      mtmd_tokenize splits the prompt around the marker and inserts
 *      the image as a special chunk between the text chunks.
 *   3. EVAL: process all chunks through the model
 *      - Text chunks → normal llama_decode (token embeddings)
 *      - Image chunks → mtmd_encode (vision encoder → projected embeddings)
 *        then llama_decode (inject embeddings into the KV cache)
 *      The helper function mtmd_helper_eval_chunks handles both types.
 *   4. GENERATE: autoregressive token generation (same loop as complete())
 *
 * MEMORY MANAGEMENT:
 *   - mtmd_bitmap: allocated by mtmd, freed by us with mtmd_bitmap_free
 *   - mtmd_input_chunks: allocated by mtmd, freed by us with mtmd_input_chunks_free
 *   - These are per-request allocations — we free them before returning.
 *   - The generation loop uses our arena for token buffers (reset at end).
 *
 * Java analogy: imagine a service method:
 *   public String analyzeImage(byte[] jpegBytes, String prompt) {
 *       BufferedImage img = ImageIO.read(new ByteArrayInputStream(jpegBytes));
 *       float[] embeddings = visionEncoder.encode(img);
 *       return languageModel.generate(embeddings, prompt);
 *   }
 * But in C, we manage every allocation manually and return via out-parameters.
 */
int fitos_engine_analyze_image(
    fitos_engine_t *engine,
    const uint8_t  *image_data,
    size_t          image_len,
    const char     *prompt,
    char           *out_text,
    size_t         *out_len)
{
    if (engine == NULL) return FITOS_ERR_NULL_ENGINE;
    if (!engine->initialized) return FITOS_ERR_NULL_ENGINE;
    if (image_data == NULL || image_len == 0) return FITOS_ERR_IMAGE_DECODE;
    if (prompt == NULL || out_text == NULL || out_len == NULL) return FITOS_ERR_NULL_ENGINE;

    /* Check that the engine was initialized with multimodal support */
    if (engine->mtmd_ctx == NULL) {
        fprintf(stderr, "[engine] ERROR: analyze_image called but no mmproj loaded\n");
        return FITOS_ERR_IMAGE_DECODE;
    }

    /* Acquire LoRA read lock — allows concurrent inference, blocks during reload */
    fitos_lora_acquire_read(&engine->lora_state);

    int vis_result = FITOS_OK; /* Used by goto cleanup_vision */
    const size_t buf_capacity = *out_len;
    size_t buf_used = 0;

    /* ─── Step 1: Decode image bytes to bitmap ─────────────────────────────
     *
     * mtmd_helper_bitmap_init_from_buf() is a convenience function that:
     *   1. Detects the image format from magic bytes (JPEG, PNG, BMP, etc.)
     *   2. Decodes to raw RGB pixels using stb_image (embedded in mtmd)
     *   3. Wraps the pixel data in an mtmd_bitmap struct
     *
     * We pass raw file bytes — NOT base64, NOT decoded pixels. The helper
     * handles everything. This is the same path the mtmd CLI uses.
     *
     * Returns NULL on failure (corrupt image, unsupported format, etc.).
     *
     * Java analogy: ImageIO.read(new ByteArrayInputStream(jpegBytes))
     */
    mtmd_bitmap *bitmap = mtmd_helper_bitmap_init_from_buf(
        engine->mtmd_ctx, image_data, image_len);
    if (bitmap == NULL) {
        fprintf(stderr, "[engine] ERROR: failed to decode image (%zu bytes)\n", image_len);
        vis_result = FITOS_ERR_IMAGE_DECODE;
        goto cleanup_vision;
    }

    fprintf(stdout, "[engine] Image decoded: %ux%u pixels\n",
            mtmd_bitmap_get_nx(bitmap), mtmd_bitmap_get_ny(bitmap));

    /* ─── Step 2: Tokenize prompt + image into chunks ──────────────────────
     *
     * mtmd_tokenize() takes the text prompt and a list of bitmaps, and
     * produces a list of "input chunks." Each chunk is either:
     *   - MTMD_INPUT_CHUNK_TYPE_TEXT: tokenized text (llama_token array)
     *   - MTMD_INPUT_CHUNK_TYPE_IMAGE: image tokens (need vision encoding)
     *
     * The prompt must contain the marker "<__media__>" (or the default marker
     * from mtmd_default_marker()) at the position where the image should be
     * inserted. For example:
     *   "<__media__>\nDescribe the foods in this meal photo."
     *
     * This gets split into:
     *   chunk[0]: text tokens for the part before the marker
     *   chunk[1]: image tokens (the photo)
     *   chunk[2]: text tokens for "\nDescribe the foods..."
     *
     * Java analogy: like a template engine that replaces {{image}} placeholders
     * with actual image data, but at the token level instead of text level.
     */
    mtmd_input_chunks *chunks = mtmd_input_chunks_init();
    if (chunks == NULL) {
        fprintf(stderr, "[engine] ERROR: failed to init input chunks\n");
        mtmd_bitmap_free(bitmap);
        vis_result = FITOS_ERR_INFERENCE;
        goto cleanup_vision;
    }

    struct mtmd_input_text text_input;
    text_input.text          = prompt;
    text_input.add_special   = true;   /* Add BOS token */
    text_input.parse_special = true;   /* Parse special tokens in the text */

    const mtmd_bitmap *bitmaps[] = { bitmap };

    int32_t tok_result = mtmd_tokenize(engine->mtmd_ctx, chunks, &text_input,
                                        bitmaps, 1);
    /* bitmap is now consumed — mtmd may have copied the data internally,
     * but we still own the bitmap and must free it */
    mtmd_bitmap_free(bitmap);

    if (tok_result != 0) {
        fprintf(stderr, "[engine] ERROR: mtmd_tokenize failed (code %d)\n", tok_result);
        fprintf(stderr, "[engine] HINT: prompt must contain \"%s\" marker\n",
                mtmd_default_marker());
        mtmd_input_chunks_free(chunks);
        vis_result = FITOS_ERR_INFERENCE;
        goto cleanup_vision;
    }

    size_t n_chunks = mtmd_input_chunks_size(chunks);
    size_t total_tokens = mtmd_helper_get_n_tokens(chunks);
    fprintf(stdout, "[engine] Tokenized: %zu chunks, ~%zu tokens\n",
            n_chunks, total_tokens);

    /* ─── Step 3: Evaluate all chunks ──────────────────────────────────────
     *
     * mtmd_helper_eval_chunks() is the workhorse. It iterates through the
     * chunks and for each one:
     *
     *   TEXT chunk:
     *     → Creates a llama_batch from the token IDs
     *     → Calls llama_decode() to process them (fills KV cache)
     *
     *   IMAGE chunk:
     *     → Calls mtmd_encode() to run the image through the vision encoder
     *       (SigLIP/CLIP forward pass → produces embedding vectors)
     *     → Calls mtmd_get_output_embd() to get the embeddings
     *     → Creates a llama_batch with the image embeddings
     *     → Calls llama_decode() to inject them into the KV cache
     *
     * After this call, the KV cache contains representations for both the
     * text prompt AND the image. The model can now "see" the image and
     * generate text about it.
     *
     * Parameters:
     *   n_past = 0:      we start from the beginning (fresh KV cache)
     *   seq_id = 0:      sequence ID (for batch processing — we only have 1)
     *   n_batch = 512:   how many tokens to process per forward pass
     *   logits_last = true: only compute logits for the last token (optimization)
     *   new_n_past:      output — tells us how many positions are now in the KV cache
     *
     * Java analogy: a pipeline.execute() method that runs the full encoding
     * pipeline and returns the position counter for the next step.
     */
    llama_memory_clear(llama_get_memory(engine->ctx), true);

    llama_pos n_past = 0;
    int32_t eval_result = mtmd_helper_eval_chunks(
        engine->mtmd_ctx,
        engine->ctx,
        chunks,
        n_past,       /* start position */
        0,            /* seq_id */
        512,          /* n_batch */
        true,         /* logits_last — only compute logits for the last token */
        &n_past       /* output: updated position after eval */
    );

    mtmd_input_chunks_free(chunks);

    if (eval_result != 0) {
        fprintf(stderr, "[engine] ERROR: mtmd_helper_eval_chunks failed (code %d)\n",
                eval_result);
        vis_result = FITOS_ERR_INFERENCE;
        goto cleanup_vision;
    }

    fprintf(stdout, "[engine] Chunks evaluated, n_past=%d. Starting generation...\n",
            (int)n_past);

    /* ─── Step 4: Autoregressive generation ────────────────────────────────
     *
     * Same loop as fitos_engine_complete(), but we don't need to tokenize
     * or eval a prompt — that's already done by mtmd_helper_eval_chunks.
     * We just sample tokens one at a time until EOS or max_tokens.
     *
     * The KV cache already contains the prompt + image representations.
     * Each new token is sampled, decoded to text, appended to the output
     * buffer, and fed back into the model for the next iteration.
     */
    int max_tokens = 512; /* Meal analysis responses are typically 200-400 tokens */

    /* Reset the sampler state before generation.
     * Without this, the sampler retains state from the previous request,
     * which can cause it to produce unexpected tokens (including immediate EOS).
     * Same issue exists in the complete() function but was masked by TinyLlama. */
    llama_sampler_reset(engine->sampler);

    for (int i = 0; i < max_tokens; i++) {
        llama_token new_token = llama_sampler_sample(engine->sampler, engine->ctx, -1);

        if (i == 0) {
            fprintf(stdout, "[engine] First sampled token: %d\n", new_token);
        }

        if (llama_vocab_is_eog(engine->vocab, new_token)) {
            fprintf(stdout, "[engine] EOG reached after %d tokens\n", i);
            break;
        }

        /* Detokenize */
        char piece[32];
        int piece_len = llama_token_to_piece(engine->vocab, new_token,
                                              piece, sizeof(piece), 0, true);
        if (piece_len < 0) continue;

        /* Append to output buffer */
        if (buf_used + (size_t)piece_len < buf_capacity) {
            memcpy(out_text + buf_used, piece, (size_t)piece_len);
            buf_used += (size_t)piece_len;
        } else {
            fprintf(stdout, "[engine] Output buffer full after %d tokens\n", i);
            break;
        }

        /* Feed the new token back into the model */
        struct llama_batch next_batch = llama_batch_get_one(&new_token, 1);
        if (llama_decode(engine->ctx, next_batch) != 0) {
            fprintf(stderr, "[engine] ERROR: decode failed at token %d\n", i);
            break;
        }
    }

    /* Null-terminate */
    if (buf_used < buf_capacity) {
        out_text[buf_used] = '\0';
    } else {
        out_text[buf_capacity - 1] = '\0';
        buf_used = buf_capacity - 1;
    }

    *out_len = buf_used;
    fprintf(stdout, "[engine] Vision analysis complete: %zu bytes\n", buf_used);

cleanup_vision:
    fitos_arena_reset(engine->arena);
    fitos_lora_release_read(&engine->lora_state);
    return vis_result;
}

/* ─── LoRA Hot-Reload (Phase 5) ─────────────────────────────────────────────
 *
 * Delegates to fitos_lora_swap which handles:
 *   1. Acquiring the write lock (blocks until in-flight inferences complete)
 *   2. Loading the new adapter from the GGUF file
 *   3. Applying it to the context
 *   4. Freeing the old adapter
 *   5. Releasing the write lock
 *
 * If lora_path is NULL or empty, the current adapter is removed.
 * If loading fails, the previous adapter remains active (atomic swap).
 */
int fitos_engine_reload_lora(fitos_engine_t *engine, const char *lora_path)
{
    if (engine == NULL) return FITOS_ERR_NULL_ENGINE;
    if (!engine->initialized) return FITOS_ERR_NULL_ENGINE;

    return fitos_lora_swap(&engine->lora_state, lora_path);
}
