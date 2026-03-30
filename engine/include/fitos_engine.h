/*
 * fitos_engine.h — Public C API for the FitOS inference engine.
 *
 * This file is the ONLY interface between the C engine and the Go server.
 * The Go server includes this header via cgo and calls these functions.
 *
 * === C CONCEPTS FOR JAVA DEVELOPERS ===
 *
 * HEADER FILES (.h):
 *   In Java, a class's public methods are visible to anyone who imports it.
 *   In C, there's no "import" — instead, you declare function signatures in
 *   a header file (.h) and #include it wherever you need those functions.
 *   Think of a .h file as a Java interface: it declares WHAT exists,
 *   but the implementation lives in a separate .c file.
 *
 * INCLUDE GUARDS (#ifndef / #define / #endif):
 *   If two files both #include this header, without guards the compiler would
 *   see duplicate declarations and error out. The #ifndef pattern ensures the
 *   header body is only processed once per compilation unit. This is like
 *   Java's implicit "a class is only loaded once" guarantee, but manual.
 *
 * OPAQUE POINTERS (typedef struct fitos_engine fitos_engine_t):
 *   We declare the struct name but never define its fields here. The caller
 *   only ever holds a pointer (*fitos_engine_t) and passes it to our functions.
 *   This is C's version of encapsulation — like coding to an interface in Java.
 *   The actual struct definition is private to engine.c.
 */

#ifndef FITOS_ENGINE_H
#define FITOS_ENGINE_H

#include <stddef.h>   /* size_t — unsigned integer type for sizes/lengths */
#include <stdint.h>   /* uint8_t, int32_t, etc. — fixed-width integer types */

/*
 * extern "C" — ONLY relevant when this header is included from C++ code.
 * C++ "mangles" function names (adds type info to the symbol name for overloading).
 * extern "C" tells the C++ compiler: "use plain C naming for these functions."
 * llama.cpp is C++, so we'll need this when linking against it later.
 * __cplusplus is a predefined macro that only exists in C++ compilers.
 */
#ifdef __cplusplus
extern "C" {
#endif

/* ─── Opaque Engine Handle ──────────────────────────────────────────────────
 *
 * "Forward declaration" — we say "there exists a struct called fitos_engine"
 * without defining what's inside it. This lets us use pointers to it.
 *
 * The _t suffix is a C convention for type names (like _T in some Java codebases).
 *
 * Java analogy:
 *   public interface FitosEngine { ... }
 *   // Callers only see the interface, never the implementation class
 */
typedef struct fitos_engine fitos_engine_t;

/* ─── Configuration ─────────────────────────────────────────────────────────
 *
 * STRUCTS are C's version of data classes / POJOs. No methods, no constructors,
 * no access modifiers. Just named fields grouped together.
 *
 * `const char *` — a pointer to a read-only C string. In C, strings are just
 * arrays of characters terminated by a null byte ('\0'). There is no String
 * class, no .length(), no garbage collection. The `const` means "this function
 * promises not to modify the string you pass in."
 *
 * Java analogy:
 *   public record EngineConfig(String modelPath, String mmprojPath,
 *                               String loraAdapterPath,
 *                               int nGpuLayers, int nThreads, int contextSize) {}
 */
typedef struct {
    const char *model_path;           /* Path to the .gguf model file */
    const char *mmproj_path;          /* Path to multimodal projector file (NULL = text-only) */
    const char *lora_adapter_path;    /* Path to LoRA adapter (NULL = no adapter) */
    int         n_gpu_layers;         /* Layers to offload to Metal GPU (-1 = all) */
    int         n_threads;            /* CPU threads for non-GPU operations */
    int         context_size;         /* KV cache context window (in tokens) */
} fitos_engine_config_t;

/* ─── Lifecycle Functions ───────────────────────────────────────────────────
 *
 * C has no constructors or destructors. Instead, we use init/free function pairs.
 * The caller is responsible for calling free — if they forget, memory leaks.
 * This is the fundamental difference from Java: YOU manage every byte of memory.
 *
 * Returns NULL on failure. In C, there are no exceptions. Error signaling uses:
 *   - NULL return for "creation failed"
 *   - Negative integer return codes for "operation failed"
 *   - errno global variable (we won't use this pattern)
 *
 * Java analogy:
 *   // Constructor that can fail:
 *   FitosEngine engine = FitosEngine.create(config); // returns null on failure
 *   // ... use engine ...
 *   engine.close(); // like AutoCloseable.close()
 */
fitos_engine_t *fitos_engine_init(const fitos_engine_config_t *config);
void            fitos_engine_free(fitos_engine_t *engine);

/* ─── Echo (Phase 1 — toolchain verification) ───────────────────────────────
 *
 * Simple function to verify the C→Go bridge works. Takes input text,
 * copies it to the output buffer prefixed with "[engine] ".
 *
 * BUFFER + LENGTH PATTERN:
 *   In Java, a String knows its own length. In C, a char* is just a memory
 *   address — it has NO length information. You must ALWAYS pass the length
 *   alongside the pointer. Forgetting this causes buffer overflows (the #1
 *   source of security vulnerabilities in C code).
 *
 *   out_text:  caller-allocated buffer (the caller decides how big it is)
 *   out_len:   IN = buffer capacity, OUT = actual bytes written
 *              This is a pointer to a size_t so the function can modify it.
 *
 *   Java analogy:
 *     // Imagine if Java had no String class and you had to do:
 *     byte[] buffer = new byte[1024];     // you allocate
 *     int[] written = new int[1];         // "out parameter" for length
 *     engine.echo(input, buffer, written); // function fills buffer
 *     String result = new String(buffer, 0, written[0]);
 *
 * Returns 0 on success, negative error code on failure.
 */
int fitos_engine_echo(
    fitos_engine_t *engine,
    const char     *input,
    char           *out_text,
    size_t         *out_len
);

/* ─── Image Analysis (Phase 3) ──────────────────────────────────────────────
 *
 * Analyzes a meal photo using the multimodal pipeline:
 *   1. Decode JPEG/PNG bytes to RGB pixels (via stb_image inside mtmd)
 *   2. Preprocess for the vision encoder (SigLIP resize + normalize)
 *   3. Encode the image through the vision model (mmproj)
 *   4. Feed image embeddings + text prompt into the language model
 *   5. Generate text response autoregressively
 *
 * The mtmd (multimodal) library from llama.cpp handles steps 1-4.
 * We handle the autoregressive generation in step 5.
 *
 * REQUIRES: mmproj_path must be set in the config when calling init.
 * If the engine was initialized without a mmproj, this returns FITOS_ERR_IMAGE_DECODE.
 *
 * image_data: raw JPEG/PNG bytes (NOT base64 — raw file bytes)
 * image_len:  byte count of image_data
 * prompt:     null-terminated text prompt — must contain "<__media__>" marker
 *             where the image should be inserted in the conversation
 * out_text:   caller-allocated buffer for the model's text response
 * out_len:    IN = buffer capacity, OUT = actual bytes written
 *
 * Java analogy: imagine a method that takes a byte[] (image file) and a String
 * (prompt), runs it through a vision+language model pipeline, and returns
 * the model's text response. But since C has no return values for complex
 * types, we use the out-parameter pattern (caller provides the buffer).
 */
int fitos_engine_analyze_image(
    fitos_engine_t *engine,
    const uint8_t  *image_data,
    size_t          image_len,
    const char     *prompt,
    char           *out_text,
    size_t         *out_len
);

/* ─── Text Completion (Phase 2) ─────────────────────────────────────────────
 *
 * Run text-only inference — send a prompt, get a completion back.
 * Used for testing model loading before we add vision in Phase 3.
 *
 * prompt:    null-terminated input text
 * out_text:  caller-allocated buffer for the model's text response
 * out_len:   IN = buffer capacity, OUT = actual bytes written
 * max_tokens: maximum number of tokens to generate (0 = use default 256)
 */
int fitos_engine_complete(
    fitos_engine_t *engine,
    const char     *prompt,
    char           *out_text,
    size_t         *out_len,
    int             max_tokens
);

/* ─── LoRA Hot-Reload (Phase 5) ─────────────────────────────────────────────
 *
 * Atomically swaps the active LoRA adapter. Thread-safe: uses a read-write
 * lock to drain in-flight inference requests before swapping.
 *
 * Java analogy: ReadWriteLock from java.util.concurrent
 */
int fitos_engine_reload_lora(fitos_engine_t *engine, const char *lora_path);

/* ─── Error Codes ───────────────────────────────────────────────────────────
 *
 * #define creates a preprocessor macro — the compiler replaces every occurrence
 * of FITOS_OK with 0 before compilation. Think of these as `static final int`
 * constants in Java, but resolved at compile time (no runtime cost).
 *
 * Convention: 0 = success, negative = error. This lets callers do:
 *   if (fitos_engine_echo(engine, ...) != FITOS_OK) { handle error }
 */
#define FITOS_OK                    0
#define FITOS_ERR_MODEL_LOAD       -1
#define FITOS_ERR_IMAGE_DECODE     -2
#define FITOS_ERR_INFERENCE        -3
#define FITOS_ERR_BUFFER_TOO_SMALL -4
#define FITOS_ERR_LORA_LOAD        -5
#define FITOS_ERR_NULL_ENGINE      -6

#ifdef __cplusplus
}
#endif

#endif /* FITOS_ENGINE_H */
