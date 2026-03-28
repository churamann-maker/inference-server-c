/*
 * engine.c — Core lifecycle implementation for the FitOS inference engine.
 *
 * === C CONCEPTS FOR JAVA DEVELOPERS ===
 *
 * SOURCE FILES (.c):
 *   This is where the actual code lives. The .h file declared WHAT exists;
 *   the .c file defines HOW it works. Like a Java class implementing an interface.
 *
 * #include:
 *   Literally copy-pastes the contents of the included file at this point.
 *   <angle brackets> = system/library headers (compiler searches system paths)
 *   "quotes"         = project headers (compiler searches local paths first)
 *
 * COMPILATION MODEL:
 *   Java compiles all .java files together and the JVM resolves references.
 *   C compiles each .c file INDEPENDENTLY into an object file (.o), then
 *   the linker combines them. Each .c file only sees what it #includes.
 *   This is why headers exist — they share declarations across files.
 */

#include "fitos_engine.h"   /* Our public API declarations */

#include <stdio.h>    /* printf, snprintf — formatted I/O (like System.out.printf) */
#include <stdlib.h>   /* malloc, free, exit — memory allocation + program control */
#include <string.h>   /* strlen, memcpy, snprintf — string/memory manipulation */

/*
 * THE OPAQUE STRUCT — private implementation details.
 *
 * This struct was forward-declared in fitos_engine.h as just a name.
 * Here we define what's actually inside it. Because the header only
 * exposes a pointer (fitos_engine_t *), callers can never access these
 * fields directly — they MUST go through our API functions.
 *
 * Java analogy:
 *   // In the interface file (header):
 *   public interface FitosEngine { void echo(...); }
 *
 *   // In the implementation file (this .c file):
 *   class FitosEngineImpl implements FitosEngine {
 *       private boolean initialized;
 *       private String modelPath;
 *       // ... callers never see these fields
 *   }
 *
 * For Phase 1, the struct is minimal. In Phase 2, we'll add:
 *   - struct llama_model *model;
 *   - struct llama_context *ctx;
 *   - fitos_arena_t *arena;
 *   - fitos_lora_state_t *lora;
 */
struct fitos_engine {
    int   initialized;       /* 1 = ready, 0 = not initialized */
    char  model_path[4096];  /* Copy of the model path string */
};

/*
 * fitos_engine_init — "Constructor"
 *
 * MALLOC:
 *   malloc(size) asks the operating system for `size` bytes of memory on the
 *   heap and returns a pointer to it. If the OS can't allocate (out of memory),
 *   it returns NULL.
 *
 *   Java analogy: `new FitosEngine()` — but Java's `new` never returns null
 *   (it throws OutOfMemoryError instead). In C, you MUST check for NULL.
 *
 *   Every malloc MUST have a corresponding free, or you leak memory.
 *   Java's garbage collector does this automatically; C does not.
 *
 * SIZEOF:
 *   sizeof(struct fitos_engine) returns the byte size of the struct.
 *   Java hides object sizes from you; in C you manage memory manually,
 *   so you need to know exactly how many bytes each thing occupies.
 *
 * MEMSET:
 *   memset(ptr, 0, size) sets `size` bytes starting at `ptr` to zero.
 *   In Java, object fields are auto-initialized to 0/null/false.
 *   In C, malloc returns UNINITIALIZED memory — it contains whatever
 *   garbage was in those bytes before. Reading uninitialized memory is
 *   undefined behavior (a bug). Always zero-initialize after malloc.
 *
 * STRNCPY:
 *   strncpy(dest, src, n) copies up to n characters from src to dest.
 *   We use it instead of strcpy to prevent buffer overflow — if the source
 *   string is longer than our 4096-byte buffer, strncpy stops at the limit.
 *   Like Java's substring(0, Math.min(s.length(), 4096)).
 */
/**
 
 */
fitos_engine_t *fitos_engine_init(const fitos_engine_config_t *config)
{
    /* Validate input — defensive programming, same as Java null checks */
    if (config == NULL) {
        fprintf(stderr, "[engine] ERROR: config is NULL\n");
        return NULL;
    }

    /**
     * Validates that the model path configuration parameter has been set.
     * Returns an error or takes appropriate action if the model path is NULL,
     * indicating that no model file path was provided in the configuration.
     */
    if (config->model_path == NULL) {
        fprintf(stderr, "[engine] ERROR: model_path is NULL\n");
        return NULL;
    }

    /* Allocate the engine struct on the heap */
    fitos_engine_t *engine = (fitos_engine_t *)malloc(sizeof(fitos_engine_t));
    if (engine == NULL) {
        fprintf(stderr, "[engine] ERROR: malloc failed (out of memory)\n");
        return NULL;
    }

    /* Zero-initialize all fields */
    memset(engine, 0, sizeof(fitos_engine_t));

    /* Copy the model path into our internal buffer.
     *
     * WHY COPY? The `config->model_path` pointer might point to memory that
     * the caller frees after this function returns. If we just stored the
     * pointer, we'd have a "dangling pointer" — pointing to freed memory.
     * By copying the string, we own our own copy and don't depend on the
     * caller's memory lifetime.
     *
     * Java analogy: defensive copying — `this.path = new String(config.path)`
     * (though in Java, Strings are immutable so this is usually unnecessary).
     */
    strncpy(engine->model_path, config->model_path, sizeof(engine->model_path) - 1);
    engine->model_path[sizeof(engine->model_path) - 1] = '\0'; /* Ensure null termination */

    engine->initialized = 1;

    fprintf(stdout, "[engine] Initialized successfully. Model path: %s\n", engine->model_path);

    return engine;
}

/*
 * fitos_engine_free — "Destructor"
 *
 * FREE:
 *   free(ptr) returns the memory at `ptr` back to the operating system.
 *   After free, the pointer is "dangling" — it still holds the old address,
 *   but that memory may be reused. Using a freed pointer is undefined behavior.
 *
 *   Best practice: set the pointer to NULL after freeing. We can't do that
 *   here (we'd need a pointer-to-pointer), but the caller should do:
 *     fitos_engine_free(engine);
 *     engine = NULL;
 *
 *   Java analogy: there's no equivalent — the GC handles this. The closest
 *   is setting a reference to null to make it eligible for collection.
 */
void fitos_engine_free(fitos_engine_t *engine)
{
    if (engine == NULL) {
        return; /* Safe to call free on NULL — defensive, like Java's null check */
    }

    fprintf(stdout, "[engine] Shutting down.\n");

    /* In later phases, we'll free sub-resources here:
     *   llama_free(engine->ctx);
     *   llama_free_model(engine->model);
     *   fitos_arena_destroy(engine->arena);
     */

    free(engine);
}

/*
 * fitos_engine_echo — Phase 1 bridge verification.
 *
 * SNPRINTF:
 *   snprintf(buffer, max_size, format, ...) is like Java's String.format()
 *   but writes directly into a pre-allocated buffer. The `n` in snprintf
 *   means it will NEVER write more than max_size bytes, preventing overflow.
 *   Returns the number of characters that WOULD have been written if the
 *   buffer were large enough (useful for detecting truncation).
 *
 *   Regular sprintf() has no size limit and is DANGEROUS — never use it.
 *
 * POINTER DEREFERENCING (*out_len):
 *   `out_len` is a pointer to a size_t (a size_t*). To read or write the
 *   value it points to, we use the * operator:
 *     *out_len = 42;   // writes 42 to the caller's variable
 *     size_t x = *out_len;  // reads the caller's variable
 *
 *   Java analogy: imagine an AtomicInteger passed by reference:
 *     void foo(AtomicInteger outLen) { outLen.set(42); }
 *     // The caller sees the updated value because it's a reference.
 */
int fitos_engine_echo(
    fitos_engine_t *engine,
    const char     *input,
    char           *out_text,
    size_t         *out_len)
{
    /* Null checks — C has no NullPointerException, dereferencing NULL is a crash */
    if (engine == NULL) return FITOS_ERR_NULL_ENGINE;
    if (input == NULL || out_text == NULL || out_len == NULL) return FITOS_ERR_NULL_ENGINE;

    if (!engine->initialized) {
        return FITOS_ERR_NULL_ENGINE;
    }

    /* Format the response string into the caller's buffer */
    int written = snprintf(out_text, *out_len, "[engine] echo: %s", input);

    /*
     * snprintf returns:
     *   - The number of chars that WOULD be written (excluding null terminator)
     *   - If written >= *out_len, the output was truncated
     *
     * We check for truncation and report it as an error.
     */
    if (written < 0) {
        return FITOS_ERR_INFERENCE; /* snprintf encoding error (very rare) */
    }

    if ((size_t)written >= *out_len) {
        return FITOS_ERR_BUFFER_TOO_SMALL;
    }

    /* Update out_len to tell the caller how many bytes we actually wrote.
     * Cast to size_t because `written` is int but out_len points to size_t.
     * This is safe because we already checked written >= 0 above. */
    *out_len = (size_t)written;

    return FITOS_OK;
}

/*
 * STUB implementations — these will be filled in later phases.
 * For now they return error codes so the program compiles and links.
 */
int fitos_engine_analyze_image(
    fitos_engine_t *engine,
    const uint8_t  *image_data,
    size_t          image_len,
    const char     *prompt,
    char           *out_text,
    size_t         *out_len)
{
    (void)engine;      /* (void) cast suppresses "unused parameter" warnings */
    (void)image_data;  /* Without this, the compiler warns about each unused param */
    (void)image_len;
    (void)prompt;
    (void)out_text;
    (void)out_len;
    return FITOS_ERR_INFERENCE; /* Not yet implemented */
}

int fitos_engine_reload_lora(fitos_engine_t *engine, const char *lora_path)
{
    (void)engine;
    (void)lora_path;
    return FITOS_ERR_LORA_LOAD; /* Not yet implemented */
}
