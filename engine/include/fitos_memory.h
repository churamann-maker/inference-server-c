/*
 * fitos_memory.h — Arena allocator for request-scoped memory management.
 *
 * === ARENA ALLOCATOR FOR JAVA DEVELOPERS ===
 *
 * In Java, you allocate objects freely and the garbage collector cleans up.
 * This is convenient but has costs: GC pauses, memory fragmentation, and
 * unpredictable latency spikes — all unacceptable during real-time inference.
 *
 * An arena allocator is a different strategy:
 *   1. Allocate one BIG slab of memory up front (e.g., 16MB)
 *   2. Each allocation just bumps a pointer forward (O(1), no fragmentation)
 *   3. When the request is done, reset the pointer to the start (instant free-all)
 *
 * It's like a whiteboard: you write wherever there's space, and when you're
 * done with the meeting, you erase the entire board at once. You never erase
 * individual words.
 *
 * TRADE-OFF:
 *   + Allocation is O(1) — just increment a pointer
 *   + Deallocation is O(1) — just reset the pointer to 0
 *   + Zero fragmentation — memory is contiguous
 *   + No memory leaks possible — reset() frees everything
 *   - You can't free individual allocations (all-or-nothing)
 *   - You must know the max memory needed per request up front
 *
 * This is perfect for inference: each request needs ~5-10MB of temp buffers
 * (decoded image pixels, token arrays, output text). Allocate during the
 * request, reset after sending the response. No per-object tracking needed.
 *
 * ALIGNMENT:
 *   Modern CPUs read memory most efficiently at "aligned" addresses —
 *   addresses divisible by the data type's size. A float (4 bytes) should
 *   be at an address divisible by 4. A double (8 bytes) at an address
 *   divisible by 8. Misaligned access is either slower or causes a crash
 *   (depending on the CPU architecture).
 *
 *   Java handles this invisibly — the JVM always allocates objects at
 *   aligned addresses. In C, when you're managing raw memory, you must
 *   handle alignment yourself. Our arena_alloc takes an `align` parameter
 *   and pads the offset to the next aligned address before returning it.
 */

#ifndef FITOS_MEMORY_H
#define FITOS_MEMORY_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * The arena struct. Unlike fitos_engine_t, this is NOT opaque — we define
 * it in the header so that the engine code can embed it directly in the
 * engine struct (rather than through a pointer).
 *
 * When to use opaque pointers vs exposed structs:
 *   - Opaque: when the struct is complex and its internals may change often
 *     (like the engine — we'll add llama.cpp handles, LoRA state, etc.)
 *   - Exposed: when the struct is simple, stable, and performance-critical
 *     (like the arena — 3 fields that won't change, and embedding it avoids
 *     an extra pointer indirection on every allocation)
 */
typedef struct {
    uint8_t *base;      /* Start of the pre-allocated memory slab */
    size_t   capacity;  /* Total size of the slab in bytes */
    size_t   offset;    /* Current allocation point (bump pointer) */
} fitos_arena_t;

/*
 * Create a new arena with the given capacity (in bytes).
 * The entire slab is allocated once via malloc.
 * Returns NULL if allocation fails.
 *
 * Typical usage for inference:
 *   fitos_arena_t *arena = fitos_arena_create(16 * 1024 * 1024); // 16MB
 */
fitos_arena_t *fitos_arena_create(size_t capacity);

/*
 * Allocate `size` bytes from the arena with the given alignment.
 * Returns NULL if the arena doesn't have enough remaining space.
 *
 * ALIGNMENT PARAMETER:
 *   align = 1  → no alignment requirement (raw bytes)
 *   align = 4  → suitable for int32_t, float
 *   align = 8  → suitable for int64_t, double, pointers
 *   align = 16 → suitable for SIMD vectors (SSE/NEON)
 *
 * The function rounds up the current offset to the next multiple of `align`
 * before allocating. This may waste a few bytes (internal fragmentation),
 * but guarantees correct alignment.
 *
 * Java analogy: there's no equivalent — this is like a custom allocator
 * you might write in C++ with placement new, but even simpler.
 */
void *fitos_arena_alloc(fitos_arena_t *arena, size_t size, size_t align);

/*
 * Reset the arena — "free" all allocations at once.
 * Simply sets the offset back to 0. The slab memory is NOT freed or zeroed.
 * All pointers previously returned by arena_alloc become INVALID after reset.
 *
 * This is the "erase the whiteboard" operation. O(1) regardless of how many
 * allocations were made.
 */
void fitos_arena_reset(fitos_arena_t *arena);

/*
 * Destroy the arena — free the slab itself.
 * Call this only when you're done with the arena entirely (e.g., engine shutdown).
 * After this, the arena pointer is invalid.
 */
void fitos_arena_destroy(fitos_arena_t *arena);

/*
 * Returns the number of bytes currently used in the arena.
 * Useful for monitoring/debugging memory usage per request.
 */
size_t fitos_arena_used(const fitos_arena_t *arena);

/*
 * Returns the number of bytes remaining (capacity - offset).
 */
size_t fitos_arena_remaining(const fitos_arena_t *arena);

#ifdef __cplusplus
}
#endif

#endif /* FITOS_MEMORY_H */
