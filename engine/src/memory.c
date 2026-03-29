/*
 * memory.c — Arena allocator implementation.
 *
 * === BITWISE OPERATIONS FOR JAVA DEVELOPERS ===
 *
 * The alignment logic below uses bitwise AND (&) and bitwise NOT (~).
 * Java has these same operators, but you rarely use them. In C, bitwise
 * ops are fundamental for systems programming.
 *
 * To align an address to a power-of-2 boundary:
 *   aligned = (unaligned + (align - 1)) & ~(align - 1)
 *
 * Example: align offset 13 to 8-byte boundary:
 *   (13 + 7) & ~7
 *   = 20 & ~7
 *   = 20 & 0xFFFFFFF8    (all bits set except the lowest 3)
 *   = 16                  (next multiple of 8 at or above 13)
 *
 * This is faster than: ((offset + align - 1) / align) * align
 * because division is ~20 CPU cycles; bitwise AND is 1 cycle.
 * In an allocator called thousands of times per request, this matters.
 *
 * ASSERT vs RUNTIME CHECKS:
 *   assert() checks a condition in debug builds and crashes with a message
 *   if it fails. In release builds (with NDEBUG defined), asserts are
 *   compiled out entirely — zero cost. Use assert for "this should never
 *   happen" invariants. Use if/return for "this might happen at runtime" checks.
 *
 *   Java analogy: assert is like Java's assert keyword (disabled by default).
 *   But in C, assert is commonly enabled during development (unlike Java
 *   where few people use -ea).
 */

#include "fitos_memory.h"

#include <assert.h>   /* assert() — debug-only invariant checking */
#include <stdlib.h>   /* malloc, free */
#include <string.h>   /* memset */

/*
 * Helper: align a value up to the nearest multiple of `align`.
 *
 * STATIC FUNCTIONS:
 *   In C, `static` on a function means "private to this file" — other .c files
 *   cannot call it, and the linker won't export it. Without `static`, every
 *   function is globally visible (like Java's default package-private, but
 *   across ALL files, not just the same package).
 *
 *   Java analogy: `private static` helper method in a class.
 *
 * INLINE:
 *   `inline` suggests the compiler replace the function call with the function
 *   body directly (like inlining a method). For a tiny function like this,
 *   inlining avoids the function call overhead (~2-5 nanoseconds).
 *   The compiler may ignore the hint if it decides inlining isn't beneficial.
 *
 *   Java analogy: the JIT compiler does this automatically for hot methods.
 *   In C, you give the hint explicitly.
 */
static inline size_t align_up(size_t value, size_t align)
{
    assert(align > 0);
    assert((align & (align - 1)) == 0); /* align must be a power of 2 */
    return (value + (align - 1)) & ~(align - 1);
}

fitos_arena_t *fitos_arena_create(size_t capacity)
{
    if (capacity == 0) {
        return NULL;
    }

    /*
     * We allocate the arena struct AND the slab in one malloc call.
     * This is a common C optimization: instead of two allocations
     * (one for the struct, one for the slab), we allocate both together
     * and point the base pointer into the same block.
     *
     * Memory layout:
     *   [fitos_arena_t struct | ... slab memory ... ]
     *   ^                     ^
     *   arena pointer         arena->base pointer
     *
     * This reduces malloc calls (each malloc has overhead for bookkeeping)
     * and improves cache locality (struct and data are adjacent in memory).
     *
     * Java analogy: there's no equivalent. Java objects can't be allocated
     * adjacent to their internal arrays. The JVM decides memory layout.
     */
    size_t total = sizeof(fitos_arena_t) + capacity;
    uint8_t *raw = (uint8_t *)malloc(total);
    if (raw == NULL) {
        return NULL;
    }

    fitos_arena_t *arena = (fitos_arena_t *)raw;
    arena->base     = raw + sizeof(fitos_arena_t); /* slab starts after the struct */
    arena->capacity = capacity;
    arena->offset   = 0;

    return arena;
}

void *fitos_arena_alloc(fitos_arena_t *arena, size_t size, size_t align)
{
    if (arena == NULL || size == 0) {
        return NULL;
    }

    /* Default alignment to 8 bytes (suitable for most types) */
    if (align == 0) {
        align = 8;
    }

    /* Round the current offset up to the required alignment */
    size_t aligned_offset = align_up(arena->offset, align);

    /* Check if we have enough space remaining */
    if (aligned_offset + size > arena->capacity) {
        return NULL; /* Out of arena space — caller should handle this */
    }

    /* Return a pointer to the aligned position in the slab */
    void *ptr = arena->base + aligned_offset;

    /* Bump the offset past this allocation */
    arena->offset = aligned_offset + size;

    return ptr;
}

void fitos_arena_reset(fitos_arena_t *arena)
{
    if (arena == NULL) {
        return;
    }

    /*
     * Just reset the offset. We do NOT zero the memory — that would be
     * wasted work since the next allocations will overwrite it anyway.
     *
     * If you needed zeroed memory, you'd call memset in arena_alloc instead.
     * Some security-sensitive code does zero on reset to prevent data leaks,
     * but for inference buffers it's unnecessary overhead.
     */
    arena->offset = 0;
}

void fitos_arena_destroy(fitos_arena_t *arena)
{
    if (arena == NULL) {
        return;
    }

    /*
     * Since we allocated the struct and slab in one malloc call,
     * a single free() releases everything. If we had used two mallocs,
     * we'd need two frees (and would have to remember the right order).
     *
     * This is why the "single allocation" trick is popular in C:
     * it makes cleanup trivial.
     */
    free(arena);
}

size_t fitos_arena_used(const fitos_arena_t *arena)
{
    if (arena == NULL) return 0;
    return arena->offset;
}

size_t fitos_arena_remaining(const fitos_arena_t *arena)
{
    if (arena == NULL) return 0;
    return arena->capacity - arena->offset;
}
