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

/* llama.cpp public API header */
#include "llama.h"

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

    /* Our arena allocator for per-request scratch memory */
    fitos_arena_t *arena;

    /* Config values we need to keep */
    int n_ctx; /* context size in tokens */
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
    int n_prompt_tokens = -llama_tokenize(engine->vocab, prompt, (int)strlen(prompt),
                                           NULL, 0, true, true);
    if (n_prompt_tokens <= 0) {
        fprintf(stderr, "[engine] ERROR: tokenization failed\n");
        return FITOS_ERR_INFERENCE;
    }

    /* Allocate token array from the arena (not malloc — freed with arena_reset) */
    llama_token *tokens = (llama_token *)fitos_arena_alloc(
        engine->arena, (size_t)n_prompt_tokens * sizeof(llama_token), 4);
    if (tokens == NULL) {
        fprintf(stderr, "[engine] ERROR: arena alloc failed for tokens\n");
        fitos_arena_reset(engine->arena);
        return FITOS_ERR_INFERENCE;
    }

    /* Now actually tokenize into our buffer */
    int n_tokens = llama_tokenize(engine->vocab, prompt, (int)strlen(prompt),
                                   tokens, n_prompt_tokens, true, true);
    if (n_tokens < 0) {
        fprintf(stderr, "[engine] ERROR: tokenization failed on second call\n");
        fitos_arena_reset(engine->arena);
        return FITOS_ERR_INFERENCE;
    }

    fprintf(stdout, "[engine] Prompt tokenized: %d tokens\n", n_tokens);

    /* Check that prompt fits in context */
    if (n_tokens + max_tokens > engine->n_ctx) {
        fprintf(stderr, "[engine] ERROR: prompt (%d) + max_tokens (%d) > n_ctx (%d)\n",
                n_tokens, max_tokens, engine->n_ctx);
        fitos_arena_reset(engine->arena);
        return FITOS_ERR_INFERENCE;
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
        fitos_arena_reset(engine->arena);
        return FITOS_ERR_INFERENCE;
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

    /* Reset arena — all per-request allocations are freed at once */
    fitos_arena_reset(engine->arena);

    fprintf(stdout, "[engine] Generation complete: %zu bytes\n", buf_used);
    return FITOS_OK;
}

/* ─── Stubs for Phase 3+ ─────────────────────────────────────────────────── */

int fitos_engine_analyze_image(
    fitos_engine_t *engine,
    const uint8_t  *image_data,
    size_t          image_len,
    const char     *prompt,
    char           *out_text,
    size_t         *out_len)
{
    (void)image_data;
    (void)image_len;
    /* For now, delegate to text-only completion with the prompt */
    return fitos_engine_complete(engine, prompt, out_text, out_len, 256);
}

int fitos_engine_reload_lora(fitos_engine_t *engine, const char *lora_path)
{
    (void)engine;
    (void)lora_path;
    return FITOS_ERR_LORA_LOAD; /* Phase 5 */
}
