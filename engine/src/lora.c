/*
 * lora.c — LoRA adapter hot-reload with pthread read-write lock.
 *
 * === PTHREAD (POSIX THREADS) FOR JAVA DEVELOPERS ===
 *
 * Java's threading model is built into the language (Thread, Runnable, synchronized).
 * C has no built-in threading — instead, it uses the POSIX Threads (pthread) library,
 * which is an OS-level API available on all Unix systems (Linux, macOS, etc.).
 *
 * Key differences:
 *   Java:  synchronized(obj) { ... }     — compiler-enforced mutual exclusion
 *   C:     pthread_rwlock_wrlock(&lock);  — manual, YOU must remember to unlock
 *          ... critical section ...
 *          pthread_rwlock_unlock(&lock);
 *
 * If you forget to unlock in C, the program DEADLOCKS — hangs forever.
 * There's no SafePoint, no timeout, no stack trace dump. Just silence.
 * This is why we're careful about error paths — every path must unlock.
 *
 * === ATOMIC SWAP PATTERN ===
 *
 * When hot-reloading the adapter, we follow a "prepare then swap" pattern:
 *   1. Load the NEW adapter (outside the write lock, or inside — we do inside for simplicity)
 *   2. Acquire write lock
 *   3. Swap the pointer: old = current; current = new;
 *   4. Release write lock
 *   5. Free the old adapter
 *
 * This ensures that if the new adapter fails to load, the old one remains
 * active. No request ever sees a partially-loaded state.
 *
 * Java analogy: AtomicReference<Adapter>.compareAndSet(old, new)
 * But in C, we use the rwlock to make the swap atomic with respect to readers.
 */

#include "fitos_lora.h"
#include "fitos_engine.h"  /* for error codes */
#include "llama.h"

#include <stdio.h>
#include <string.h>

int fitos_lora_init(fitos_lora_state_t *state,
                    struct llama_model *model,
                    struct llama_context *ctx)
{
    if (state == NULL || model == NULL || ctx == NULL) {
        return -1;
    }

    memset(state, 0, sizeof(fitos_lora_state_t));

    /*
     * pthread_rwlock_init initializes the read-write lock.
     * NULL attrs = default behavior (no special options).
     *
     * This MUST be paired with pthread_rwlock_destroy later.
     * Forgetting to destroy leaks OS resources (file descriptors
     * on some implementations).
     *
     * Java analogy: new ReentrantReadWriteLock() — but in C,
     * the "constructor" is a function call on a pre-allocated struct.
     */
    int rc = pthread_rwlock_init(&state->lock, NULL);
    if (rc != 0) {
        fprintf(stderr, "[lora] ERROR: pthread_rwlock_init failed (code %d)\n", rc);
        return -1;
    }

    state->model = model;
    state->ctx = ctx;
    state->adapter = NULL;
    state->current_path[0] = '\0';
    state->initialized = 1;

    fprintf(stdout, "[lora] LoRA state initialized\n");
    return 0;
}

void fitos_lora_destroy(fitos_lora_state_t *state)
{
    if (state == NULL || !state->initialized) {
        return;
    }

    /* Free the adapter if one is loaded */
    if (state->adapter) {
        llama_adapter_lora_free(state->adapter);
        state->adapter = NULL;
        fprintf(stdout, "[lora] Adapter freed\n");
    }

    /*
     * Destroy the rwlock. This is the "destructor" for the lock.
     * Must NOT be called while any thread holds the lock — undefined behavior.
     * We only call this during engine shutdown when no requests are in flight.
     */
    pthread_rwlock_destroy(&state->lock);
    state->initialized = 0;

    fprintf(stdout, "[lora] LoRA state destroyed\n");
}

int fitos_lora_acquire_read(fitos_lora_state_t *state)
{
    if (state == NULL || !state->initialized) {
        return -1;
    }

    /*
     * pthread_rwlock_rdlock — acquire a READ lock.
     *
     * BLOCKING BEHAVIOR:
     *   - If no writer holds the lock: returns immediately (shared access).
     *   - If a writer holds the lock: blocks until the writer releases.
     *   - Multiple readers can hold the lock simultaneously.
     *
     * Java equivalent: lock.readLock().lock()
     *
     * This call can block indefinitely if a writer never releases.
     * In practice, our writer (lora_swap) always releases quickly.
     */
    return pthread_rwlock_rdlock(&state->lock);
}

void fitos_lora_release_read(fitos_lora_state_t *state)
{
    if (state == NULL || !state->initialized) {
        return;
    }

    /*
     * pthread_rwlock_unlock — release any lock (read or write).
     * Unlike Java's ReadWriteLock where read and write have separate
     * unlock methods, pthread uses one unlock function for both.
     */
    pthread_rwlock_unlock(&state->lock);
}

int fitos_lora_swap(fitos_lora_state_t *state, const char *new_path)
{
    if (state == NULL || !state->initialized) {
        return FITOS_ERR_LORA_LOAD;
    }

    /*
     * ─── WRITE LOCK ACQUISITION ─────────────────────────────────────
     *
     * pthread_rwlock_wrlock — acquire an EXCLUSIVE write lock.
     *
     * BLOCKING BEHAVIOR:
     *   - Waits for ALL current readers to release their read locks
     *   - Waits for any current writer to release (only one writer at a time)
     *   - Once acquired, ALL new rdlock calls block until we release
     *
     * This is the "drain" behavior: in-flight inference requests finish
     * normally (they already hold read locks), but new requests wait.
     * The swap itself is very fast (pointer swap + free), so the wait
     * is typically a few milliseconds.
     *
     * Java equivalent: lock.writeLock().lock()
     *
     * DEADLOCK RISK:
     *   If this thread already holds a read lock, wrlock will deadlock
     *   (it waits for all readers, including itself). This is called
     *   "lock upgrade" and pthread doesn't support it. We avoid this
     *   by never calling swap from an inference path.
     */
    fprintf(stdout, "[lora] Acquiring write lock for adapter swap...\n");
    int rc = pthread_rwlock_wrlock(&state->lock);
    if (rc != 0) {
        fprintf(stderr, "[lora] ERROR: wrlock failed (code %d)\n", rc);
        return FITOS_ERR_LORA_LOAD;
    }

    fprintf(stdout, "[lora] Write lock acquired\n");

    /* Save old adapter for cleanup after swap */
    struct llama_adapter_lora *old_adapter = state->adapter;

    /* Handle removal (NULL or empty path) */
    if (new_path == NULL || new_path[0] == '\0') {
        state->adapter = NULL;
        state->current_path[0] = '\0';

        /* Clear adapters from context */
        llama_set_adapters_lora(state->ctx, NULL, 0, NULL);

        pthread_rwlock_unlock(&state->lock);

        /* Free old adapter outside the lock (it's safe, no one references it) */
        if (old_adapter) {
            llama_adapter_lora_free(old_adapter);
            fprintf(stdout, "[lora] Adapter removed\n");
        }
        return FITOS_OK;
    }

    /* Load the new adapter */
    fprintf(stdout, "[lora] Loading adapter: %s\n", new_path);
    struct llama_adapter_lora *new_adapter = llama_adapter_lora_init(state->model, new_path);
    if (new_adapter == NULL) {
        fprintf(stderr, "[lora] ERROR: failed to load adapter from %s\n", new_path);
        /* Keep old adapter active — atomic swap failed, rollback */
        pthread_rwlock_unlock(&state->lock);
        return FITOS_ERR_LORA_LOAD;
    }

    /* Apply the new adapter to the context with scale = 1.0 */
    float scale = 1.0f;
    int32_t set_rc = llama_set_adapters_lora(state->ctx, &new_adapter, 1, &scale);
    if (set_rc != 0) {
        fprintf(stderr, "[lora] ERROR: failed to set adapter on context (code %d)\n", set_rc);
        llama_adapter_lora_free(new_adapter);
        /* Keep old adapter active */
        pthread_rwlock_unlock(&state->lock);
        return FITOS_ERR_LORA_LOAD;
    }

    /* Swap pointers */
    state->adapter = new_adapter;
    strncpy(state->current_path, new_path, sizeof(state->current_path) - 1);
    state->current_path[sizeof(state->current_path) - 1] = '\0';

    /* Release write lock — new requests will use the new adapter */
    pthread_rwlock_unlock(&state->lock);

    /* Free old adapter outside the lock */
    if (old_adapter) {
        llama_adapter_lora_free(old_adapter);
    }

    fprintf(stdout, "[lora] Adapter swapped successfully: %s\n", new_path);
    return FITOS_OK;
}

const char *fitos_lora_current_path(fitos_lora_state_t *state)
{
    if (state == NULL || !state->initialized) {
        return "";
    }

    /* Quick read-lock to get a consistent view of the path */
    pthread_rwlock_rdlock(&state->lock);
    const char *path = state->current_path;
    pthread_rwlock_unlock(&state->lock);

    return path;
}
