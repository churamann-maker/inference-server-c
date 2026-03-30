// Package bridge wraps the C inference engine for use from Go.
//
// === GO CONCEPTS FOR JAVA DEVELOPERS ===
//
// PACKAGES:
//   Go organizes code into packages (like Java packages). Every .go file starts
//   with `package <name>`. Unlike Java, the package name matches the DIRECTORY name,
//   not a reverse-domain hierarchy. `package bridge` means this file lives in the
//   `bridge/` directory.
//
// IMPORTS:
//   Go uses `import` like Java, but there's no wildcard import (no `import *`).
//   Each imported package is referenced by its last path segment:
//     import "fmt"        → use as fmt.Println(...)
//     import "unsafe"     → use as unsafe.Pointer(...)
//
// EXPORTED vs UNEXPORTED:
//   Java uses public/private/protected keywords. Go uses CAPITALIZATION:
//     Engine  → exported (public) — visible outside this package
//     engine  → unexported (private) — only visible within this package
//   This applies to types, functions, struct fields — everything.
//
package bridge

/*
#cgo CFLAGS: -I${SRCDIR}/../../engine/include
#cgo LDFLAGS: -L${SRCDIR}/../../engine/build -lfitos_engine

#include "fitos_engine.h"
#include <stdlib.h>
*/
import "C"

// ─── CGO EXPLANATION ────────────────────────────────────────────────────────
//
// The comment block above `import "C"` is SPECIAL. It's not a regular comment —
// cgo parses it as C code and compiler directives. The rules:
//
// 1. The comment block MUST be directly above `import "C"` — no blank line between them.
//    If you add a blank line, cgo ignores the directives and compilation fails.
//
// 2. #cgo CFLAGS: tells the C compiler where to find header files.
//    -I${SRCDIR}/../../engine/include = "look for .h files in engine/include/"
//    ${SRCDIR} = the directory containing THIS .go file (server/bridge/)
//
// 3. #cgo LDFLAGS: tells the linker where to find the compiled library.
//    -L.../engine/build = "look for .a files in engine/build/"
//    -lfitos_engine = "link against libfitos_engine.a"
//    The -l flag strips "lib" prefix and ".a" suffix automatically.
//
// 4. #include "fitos_engine.h" — includes our C header so we can call its functions.
//    #include <stdlib.h> — needed for C.free() to release C-allocated memory.
//
// 5. `import "C"` is a PSEUDO-PACKAGE. It doesn't exist on disk. It's cgo's
//    magic bridge that exposes all C declarations as Go symbols:
//      C.fitos_engine_init(...)     — calls our C function
//      C.CString("hello")          — converts Go string to C char*
//      C.free(unsafe.Pointer(ptr))  — frees C-allocated memory
//
// Java analogy: this is similar to JNI (Java Native Interface), where you
// declare `native` methods and the JVM calls into a C shared library.
// cgo is Go's equivalent but with much less boilerplate than JNI.
//
// ─────────────────────────────────────────────────────────────────────────────

import (
	"errors"
	"fmt"
	"unsafe"
)

// ─── UNSAFE PACKAGE ─────────────────────────────────────────────────────────
//
// `unsafe` is Go's escape hatch for pointer manipulation. Normally, Go does
// not let you cast between pointer types (it's a memory-safe language, like Java).
// But when talking to C, we need to convert between Go and C pointer types.
//
// unsafe.Pointer is a universal pointer type — like Java's Object reference
// but for raw memory addresses. It can be converted to/from any pointer type.
//
// You should ONLY use `unsafe` at the boundary between Go and C. Never in
// regular Go code — it defeats Go's memory safety guarantees.
// ─────────────────────────────────────────────────────────────────────────────

// Engine wraps the C fitos_engine_t opaque handle.
//
// GO STRUCTS vs JAVA CLASSES:
//   Go has no classes, no inheritance, no constructors. A struct is just a
//   collection of fields (like a Java record). "Methods" are functions with
//   a "receiver" — a special first parameter that binds the function to a type:
//
//     func (e *Engine) Echo(...)    ← Go method (receiver = *Engine)
//     public String echo(...)       ← Java method (implicit `this`)
//
//   The receiver `e` is like Java's `this`, but explicit and named.
//
type Engine struct {
	handle *C.fitos_engine_t // The C opaque pointer — Go sees it as an opaque type too
}

// NewEngine creates and initializes the C inference engine.
//
// GO CONSTRUCTOR PATTERN:
//   Go has no constructors. By convention, you write a function called
//   New<TypeName> that returns a pointer to the type. This is the "constructor."
//
//   func NewEngine(config Config) (*Engine, error)
//
//   The (value, error) return pattern is Go's equivalent of Java's
//   try/catch — more on this below.
//
// MULTIPLE RETURN VALUES:
//   Go functions can return multiple values. This is used EVERYWHERE for
//   error handling: the last return value is an `error` (nil = success).
//
//   Java:   Engine engine = new Engine(config);  // throws on failure
//   Go:     engine, err := NewEngine(config)     // err != nil on failure
//
// NewEngine creates and initializes the C inference engine.
//
// modelPath:  path to the GGUF text model file (required)
// mmprojPath: path to the multimodal projector GGUF file (optional — "" for text-only)
//
// When mmprojPath is provided, the engine supports vision (AnalyzeImage).
// When empty, only text completion (Complete) is available.
//
// VARIADIC PATTERN (overloading workaround):
//   Go has no method overloading. To keep backward compatibility with Phase 2
//   callers that only pass modelPath, we could use variadic args:
//     func NewEngine(modelPath string, opts ...string) (*Engine, error)
//   But that's less readable. Instead, we add the parameter explicitly and
//   update the one caller (main.go). In Go, changing function signatures
//   and fixing callers is preferred over cleverness.
//
func NewEngine(modelPath string, mmprojPath string) (*Engine, error) {
	// ─── C.CString ──────────────────────────────────────────────────────
	//
	// Go strings and C strings are fundamentally different:
	//   Go string: a struct with a pointer + length (like Java's String)
	//   C string:  a char* pointer to null-terminated bytes (no length field)
	//
	// C.CString converts a Go string to a C string by:
	//   1. Allocating memory on the C HEAP (using malloc internally)
	//   2. Copying the Go string bytes into it
	//   3. Adding a '\0' null terminator
	//
	// CRITICAL: C.CString allocates C memory that Go's garbage collector
	// CANNOT see or free. You MUST call C.free() on it, or it leaks.
	//
	// `defer` schedules a function call to run when the enclosing function
	// returns — like Java's try-with-resources or finally block:
	//
	//   Java:  try (Resource r = new Resource()) { ... }  // auto-close
	//   Go:    cStr := C.CString(s); defer C.free(unsafe.Pointer(cStr))
	//
	cModelPath := C.CString(modelPath)
	defer C.free(unsafe.Pointer(cModelPath))

	// ─── CONDITIONAL C STRING ALLOCATION ────────────────────────────────
	//
	// mmproj_path is optional. In Go, "" means "not provided." In C, NULL
	// means "not provided." We only allocate a C string if the Go string
	// is non-empty. If empty, we pass nil (which cgo converts to C NULL).
	//
	// This pattern is common when bridging Go's zero-value semantics
	// (empty string) to C's null-pointer semantics (NULL = absent).
	//
	var cMmprojPath *C.char
	if mmprojPath != "" {
		cMmprojPath = C.CString(mmprojPath)
		defer C.free(unsafe.Pointer(cMmprojPath))
	}

	// Build the C config struct. Go can create C structs directly via cgo.
	// n_gpu_layers = 0 for CPU-only (WSL Linux, no GPU)
	// On Mac Mini with Metal, set to -1 to offload all layers to GPU
	config := C.fitos_engine_config_t{
		model_path:        cModelPath,
		mmproj_path:       cMmprojPath,
		lora_adapter_path: nil, // NULL in C — no LoRA adapter yet (Phase 5)
		n_gpu_layers:      C.int(0),
		n_threads:         C.int(4),
		context_size:      C.int(2048),
	}

	// Call the C function. cgo handles the Go→C calling convention automatically.
	handle := C.fitos_engine_init(&config)

	// Check for NULL — remember, C returns NULL on failure, not an exception.
	if handle == nil {
		return nil, errors.New("failed to initialize C inference engine")
	}

	return &Engine{handle: handle}, nil
}

// Free releases the C engine resources. Must be called when done.
//
// In Go, there's no automatic destructor. The caller is responsible for
// calling Free() — same as Java's Closeable.close() but without try-with-resources.
//
// Go convention: check for nil before operating on pointers. Unlike Java,
// calling a method on a nil pointer doesn't panic if the method handles it.
//
func (e *Engine) Free() {
	if e.handle != nil {
		C.fitos_engine_free(e.handle)
		e.handle = nil
	}
}

// Echo calls the C engine's echo function to verify the bridge works.
//
// This demonstrates the full Go→C→Go round trip:
//   1. Convert Go string to C string (C.CString)
//   2. Allocate a C buffer for the response (C.malloc)
//   3. Call the C function
//   4. Convert the C response back to a Go string (C.GoStringN)
//   5. Free all C memory (C.free)
//
func (e *Engine) Echo(input string) (string, error) {
	if e.handle == nil {
		return "", errors.New("engine not initialized")
	}

	// Convert Go string → C string
	cInput := C.CString(input)
	defer C.free(unsafe.Pointer(cInput))

	// Allocate output buffer on the C heap.
	//
	// C.malloc returns unsafe.Pointer. We cast it to *C.char because
	// that's what fitos_engine_echo expects for out_text.
	//
	// Why 1024? It's the buffer capacity — must be large enough for the
	// response. The C function will check and return BUFFER_TOO_SMALL if not.
	//
	bufSize := C.size_t(1024)
	outBuf := (*C.char)(C.malloc(bufSize))
	defer C.free(unsafe.Pointer(outBuf))

	// Call the C function. Note how `&bufSize` passes a pointer to bufSize —
	// the C function will modify it to reflect actual bytes written.
	rc := C.fitos_engine_echo(e.handle, cInput, outBuf, &bufSize)

	if rc != C.FITOS_OK {
		return "", fmt.Errorf("engine echo failed with code %d", int(rc))
	}

	// C.GoStringN copies `bufSize` bytes from the C buffer into a new Go string.
	// After this, we don't need the C buffer anymore (freed by defer above).
	//
	// Why GoStringN instead of GoString?
	//   C.GoString(ptr)       — reads until '\0' (like C's strlen)
	//   C.GoStringN(ptr, len) — reads exactly len bytes (safer, uses our known length)
	//
	result := C.GoStringN(outBuf, C.int(bufSize))
	return result, nil
}

// AnalyzeImage sends image bytes + a text prompt through the vision pipeline.
//
// This is the Phase 3 core function — it calls fitos_engine_analyze_image in C,
// which uses the mtmd library to:
//   1. Decode the image (JPEG/PNG → RGB pixels)
//   2. Encode it through the vision model (mmproj)
//   3. Feed image embeddings + prompt text into the language model
//   4. Generate a text response
//
// MEMORY FLOW (important for understanding Go↔C boundary):
//
//   imageData []byte  ← Go slice: pointer + length + capacity
//       │
//       ▼
//   C.CBytes(imageData) → unsafe.Pointer to C-heap copy
//       │                  (Go GC can't touch this memory)
//       ▼
//   fitos_engine_analyze_image()  ← C function receives raw pointer + length
//       │
//       ▼
//   outBuf (*C.char)  ← C-heap buffer we allocated for the response
//       │
//       ▼
//   C.GoStringN(outBuf, len) → Go string (copied back to Go-managed memory)
//
//   After the calls, we C.free() both CBytes and outBuf.
//
// WHY C.CBytes instead of passing the Go slice directly?
//   Go's garbage collector can MOVE memory at any time. If we passed a pointer
//   into a Go slice to C, the GC might move the slice while C is reading it.
//   C.CBytes copies the data to the C heap where the GC can't touch it.
//   This is the safe pattern — always copy across the Go↔C boundary.
//
//   Java analogy: when calling JNI, you use GetByteArrayElements() to get a
//   pinned copy of a byte[] that the JVM won't move during the native call.
//
func (e *Engine) AnalyzeImage(imageData []byte, prompt string) (string, error) {
	if e.handle == nil {
		return "", errors.New("engine not initialized")
	}

	if len(imageData) == 0 {
		return "", errors.New("image data is empty")
	}

	// Copy image bytes to C heap (safe from Go GC)
	cImageData := C.CBytes(imageData)
	defer C.free(cImageData)

	cPrompt := C.CString(prompt)
	defer C.free(unsafe.Pointer(cPrompt))

	// 16KB output buffer — vision model responses can be longer than text-only
	bufSize := C.size_t(16384)
	outBuf := (*C.char)(C.malloc(bufSize))
	defer C.free(unsafe.Pointer(outBuf))

	rc := C.fitos_engine_analyze_image(
		e.handle,
		(*C.uint8_t)(cImageData),
		C.size_t(len(imageData)),
		cPrompt,
		outBuf,
		&bufSize,
	)

	if rc != C.FITOS_OK {
		return "", fmt.Errorf("image analysis failed with code %d", int(rc))
	}

	return C.GoStringN(outBuf, C.int(bufSize)), nil
}

// Complete runs text-only inference — sends a prompt, gets a completion back.
// This is the Phase 2 test function. In Phase 3, AnalyzeImage will handle vision.
//
// maxTokens controls how many tokens the model generates. 0 = default (256).
// The output buffer is 8KB — enough for meal analysis JSON responses.
func (e *Engine) Complete(prompt string, maxTokens int) (string, error) {
	if e.handle == nil {
		return "", errors.New("engine not initialized")
	}

	cPrompt := C.CString(prompt)
	defer C.free(unsafe.Pointer(cPrompt))

	// 8KB output buffer — meal analysis JSON is typically 1-2KB
	bufSize := C.size_t(8192)
	outBuf := (*C.char)(C.malloc(bufSize))
	defer C.free(unsafe.Pointer(outBuf))

	rc := C.fitos_engine_complete(
		e.handle,
		cPrompt,
		outBuf,
		&bufSize,
		C.int(maxTokens),
	)

	if rc != C.FITOS_OK {
		return "", fmt.Errorf("completion failed with code %d", int(rc))
	}

	return C.GoStringN(outBuf, C.int(bufSize)), nil
}

// ReloadLoRA hot-swaps the LoRA adapter on the C engine.
//
// This triggers the pthread write lock in C:
//   1. Wait for all in-flight inference requests to finish (read locks released)
//   2. Block new inference requests
//   3. Load new adapter, apply to context, free old
//   4. Release write lock — new requests use the updated adapter
//
// If loraPath is empty, the current adapter is removed (base model only).
// If loading fails, the previous adapter remains active — atomic swap.
//
func (e *Engine) ReloadLoRA(loraPath string) error {
	if e.handle == nil {
		return errors.New("engine not initialized")
	}

	var cLoraPath *C.char
	if loraPath != "" {
		cLoraPath = C.CString(loraPath)
		defer C.free(unsafe.Pointer(cLoraPath))
	}

	rc := C.fitos_engine_reload_lora(e.handle, cLoraPath)
	if rc != C.FITOS_OK {
		return fmt.Errorf("LoRA reload failed with code %d", int(rc))
	}

	return nil
}
