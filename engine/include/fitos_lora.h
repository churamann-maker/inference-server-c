/*
 * fitos_lora.h — LoRA adapter hot-reload with concurrency control.
 *
 * === PTHREAD READ-WRITE LOCKS FOR JAVA DEVELOPERS ===
 *
 * Java has ReadWriteLock in java.util.concurrent:
 *   ReadWriteLock lock = new ReentrantReadWriteLock();
 *   lock.readLock().lock();    // multiple readers OK
 *   lock.writeLock().lock();   // exclusive — waits for all readers
 *
 * C has pthread_rwlock_t (POSIX threads), which works identically:
 *   pthread_rwlock_rdlock(&lock);  // multiple readers OK
 *   pthread_rwlock_wrlock(&lock);  // exclusive — waits for all readers
 *
 * WHY WE NEED THIS:
 *   The Go server handles multiple HTTP requests concurrently (goroutines).
 *   Each /analyze request calls into C for inference, which reads the LoRA
 *   adapter weights. If we hot-reload the adapter while an inference is
 *   running, we'd get a data race — the inference thread reads adapter
 *   weights while the reload thread frees and replaces them.
 *
 *   Solution:
 *   - Inference requests acquire a READ lock (concurrent — many at once)
 *   - LoRA reload acquires a WRITE lock (exclusive — blocks until all
 *     current readers finish, then prevents new readers until done)
 *
 *   This gives us zero-downtime reloads: in-flight requests complete
 *   normally, new requests wait briefly, and once the swap is done,
 *   all new requests use the updated adapter.
 *
 * PTHREAD vs GO SYNC:
 *   Go has sync.RWMutex which does the same thing. But our lock must
 *   protect C memory (the adapter pointer), so it lives in C. Go's
 *   sync primitives can't protect C heap allocations because the Go
 *   runtime doesn't know about C memory.
 */

#ifndef FITOS_LORA_H
#define FITOS_LORA_H

#include <pthread.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Forward declarations — these types are defined in llama.h */
struct llama_model;
struct llama_context;
struct llama_adapter_lora;

/*
 * LoRA state — manages the currently loaded adapter and its concurrency lock.
 *
 * Unlike the arena (exposed struct) or engine (opaque pointer), this uses
 * a MIDDLE GROUND: the struct is defined in the header (not opaque) because
 * the engine needs to embed it directly, but callers should only use it
 * through the fitos_lora_* functions.
 *
 * Java analogy:
 *   class LoraState {
 *       private final ReadWriteLock lock = new ReentrantReadWriteLock();
 *       private volatile LoraAdapter adapter;  // volatile = visible across threads
 *       private String currentPath;
 *   }
 *
 * The `volatile` equivalent in C is that we always access `adapter` while
 * holding the lock — this ensures memory visibility across CPU cores
 * (the lock acts as a memory barrier).
 */
typedef struct {
    pthread_rwlock_t lock;                  /* Read-write lock */
    struct llama_model *model;              /* Pointer to the model (not owned) */
    struct llama_context *ctx;              /* Pointer to the context (not owned) */
    struct llama_adapter_lora *adapter;     /* Currently loaded adapter (owned, may be NULL) */
    char current_path[4096];               /* Path of the current adapter */
    int  initialized;                       /* Whether the lock has been initialized */
} fitos_lora_state_t;

/*
 * Initialize the LoRA state. Must be called before any other lora function.
 * model and ctx are borrowed references — the lora state does NOT own them.
 *
 * Returns 0 on success, -1 on failure (pthread init failed).
 */
int fitos_lora_init(fitos_lora_state_t *state,
                    struct llama_model *model,
                    struct llama_context *ctx);

/*
 * Destroy the LoRA state. Frees the adapter (if loaded) and the rwlock.
 * Must be called during engine shutdown.
 */
void fitos_lora_destroy(fitos_lora_state_t *state);

/*
 * Acquire a READ lock before inference.
 *
 * Multiple inference threads can hold read locks simultaneously.
 * If a reload (write lock) is pending, new readers will block until
 * the reload completes.
 *
 * RAII PATTERN IN C:
 *   In Java, you'd use try-finally:
 *     lock.readLock().lock();
 *     try { doInference(); } finally { lock.readLock().unlock(); }
 *
 *   In C, there's no finally. The caller MUST pair every acquire_read
 *   with a release_read, even on error paths. Missing a release causes
 *   a permanent deadlock — reloads will wait forever.
 *
 * Returns 0 on success.
 */
int fitos_lora_acquire_read(fitos_lora_state_t *state);

/*
 * Release the READ lock after inference completes.
 */
void fitos_lora_release_read(fitos_lora_state_t *state);

/*
 * Hot-swap the LoRA adapter.
 *
 * This acquires a WRITE lock (exclusive), which:
 *   1. Waits for ALL current read locks to be released
 *   2. Prevents new read locks from being acquired
 *   3. Swaps the adapter
 *   4. Releases the write lock (readers can proceed with new adapter)
 *
 * If new_path is NULL or empty, the current adapter is removed (no adapter).
 *
 * Returns 0 on success, FITOS_ERR_LORA_LOAD on failure.
 * On failure, the previous adapter remains active (atomic swap).
 */
int fitos_lora_swap(fitos_lora_state_t *state, const char *new_path);

/*
 * Get the path of the currently loaded adapter.
 * Returns empty string if no adapter is loaded.
 * Thread-safe (acquires read lock internally).
 */
const char *fitos_lora_current_path(fitos_lora_state_t *state);

#ifdef __cplusplus
}
#endif

#endif /* FITOS_LORA_H */
