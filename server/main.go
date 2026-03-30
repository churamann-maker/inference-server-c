// Package main is the entry point for the FitOS inference server.
//
// === GO'S MAIN PACKAGE FOR JAVA DEVELOPERS ===
//
// In Java, any class with `public static void main(String[] args)` can be an entry point.
// In Go, exactly ONE package must be named `main` and contain a `func main()`.
// This is the program's entry point — like Java's main method.
//
// The `main` package is special: it produces an EXECUTABLE binary.
// All other packages produce libraries (imported by other packages).
//
package main

import (
	"context"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"syscall"

	"fitos-inference-server/server/bridge"
	"fitos-inference-server/server/handlers"
	"fitos-inference-server/server/rag"
)

// ─── CONSTANTS AND VARIABLES ────────────────────────────────────────────────
//
// Go has no `static final` keyword. Instead:
//   const = compile-time constant (like Java's `static final` for primitives)
//   var   = package-level variable (like Java's `static` field)
//
// Unlike Java, Go initializes package-level variables BEFORE main() runs.
//
const defaultPort = "8080"

func main() {
	// ─── LOG SETUP ──────────────────────────────────────────────────────
	//
	// Go's standard `log` package is minimal — no levels (INFO/WARN/ERROR),
	// no structured logging, no log4j-style configuration. It just prints
	// timestamped messages to stderr.
	//
	// For production, you'd use a structured logger like `slog` (Go 1.21+)
	// or `zerolog`. For Phase 1, the standard library is fine.
	//
	log.SetFlags(log.LstdFlags | log.Lshortfile)
	log.Println("Starting FitOS inference server...")

	// ─── PORT CONFIGURATION ─────────────────────────────────────────────
	//
	// os.Getenv reads an environment variable. Returns "" if not set.
	// No equivalent of Java's System.getProperty() with a default —
	// you handle the empty case yourself.
	//
	port := os.Getenv("FITOS_PORT")
	if port == "" {
		port = defaultPort
	}

	// ─── INITIALIZE THE C ENGINE ────────────────────────────────────────
	//
	// This calls our cgo bridge, which calls fitos_engine_init() in C.
	// The model path is a placeholder for Phase 1 — in Phase 2, this will
	// point to the actual Moondream2 GGUF file.
	//
	// := is Go's "short variable declaration" — it declares AND assigns in one line:
	//   engine, err := bridge.NewEngine(...)
	// is equivalent to:
	//   var engine *bridge.Engine
	//   var err error
	//   engine, err = bridge.NewEngine(...)
	//
	// The (value, error) pattern is Go's primary error handling mechanism.
	// You check `err != nil` after every call that can fail. Verbose, but explicit.
	//
	// Model path — use env var or default to TinyLlama for Phase 2 testing
	modelPath := os.Getenv("FITOS_MODEL_PATH")
	if modelPath == "" {
		modelPath = "models/tinyllama-1.1b-q4_k_m.gguf"
	}

	// ─── MULTIMODAL PROJECTOR PATH (Phase 3) ────────────────────────────
	//
	// The mmproj file contains the vision encoder weights. It's a separate
	// GGUF file that gets loaded alongside the text model.
	//
	// If not set, the engine runs in text-only mode (Phase 2 behavior).
	// The /api/v1/analyze endpoint will return an error if called without
	// a loaded mmproj.
	//
	// For Moondream2:
	//   FITOS_MODEL_PATH=models/moondream2-text-model-q4_k_m.gguf
	//   FITOS_MMPROJ_PATH=models/moondream2-mmproj-f16.gguf
	//
	mmprojPath := os.Getenv("FITOS_MMPROJ_PATH")

	engine, err := bridge.NewEngine(modelPath, mmprojPath)
	if err != nil {
		log.Fatalf("Failed to initialize engine: %v", err)
	}

	// ─── DEFER: CLEANUP ON EXIT ─────────────────────────────────────────
	//
	// defer schedules engine.Free() to run when main() returns.
	// This guarantees the C engine is properly freed even if we hit
	// a fatal error later. Like Java's finally block or try-with-resources.
	//
	// Multiple defers execute in LIFO order (stack — last deferred runs first).
	//
	defer engine.Free()

	log.Println("C inference engine initialized successfully")

	// ─── INITIALIZE RAG CLIENT (Phase 4) ────────────────────────────────
	//
	// The RAG client connects to PostgreSQL (pgvector) and the embedding
	// sidecar service. If either is unavailable, we log a warning and
	// continue without RAG — the /analyze endpoint will return raw model
	// output without USDA-grounded macros.
	//
	// GRACEFUL DEGRADATION:
	//   This is a deliberate design choice. The inference server should
	//   always be able to analyze photos, even if the database is down.
	//   RAG improves accuracy but isn't required for basic functionality.
	//
	//   Java analogy: like having a @ConditionalOnBean(DataSource.class)
	//   that makes the nutrition grounding optional. If the DB bean isn't
	//   available, the app starts without it.
	//
	var ragClient *rag.Client
	pgConnStr := rag.DefaultConnStr()
	embedURL := rag.DefaultEmbedURL()

	ragCtx := context.Background()
	rc, err := rag.NewClient(ragCtx, pgConnStr, embedURL)
	if err != nil {
		log.Printf("WARNING: RAG client not available (database may not be running): %v", err)
		log.Println("  → /api/v1/analyze will return raw model output without USDA macros")
	} else {
		ragClient = rc
		defer ragClient.Close(ragCtx)
		log.Println("RAG client connected to PostgreSQL")
	}

	// ─── HTTP ROUTING ───────────────────────────────────────────────────
	//
	// Go's standard library includes a production-quality HTTP server.
	// No Spring Boot, no Tomcat, no external dependencies needed.
	//
	// http.NewServeMux() creates a URL router (multiplexer).
	// mux.HandleFunc(pattern, handler) registers a route.
	//
	// Go's built-in mux is simple — it only matches URL prefixes, not HTTP methods.
	// For production, many Go projects use chi or gorilla/mux for method routing.
	//
	mux := http.NewServeMux()
	mux.HandleFunc("/api/v1/health", handlers.Health(engine))
	mux.HandleFunc("/api/v1/complete", handlers.Complete(engine))
	mux.HandleFunc("/api/v1/analyze", handlers.Analyze(engine, ragClient))
	mux.HandleFunc("/api/v1/reload-lora", handlers.ReloadLoRA(engine))
	mux.HandleFunc("/api/v1/feedback", handlers.Feedback(ragClient))

	// ─── GRACEFUL SHUTDOWN ──────────────────────────────────────────────
	//
	// CHANNELS are Go's core concurrency primitive. A channel is a typed,
	// thread-safe pipe for passing values between goroutines.
	//
	// Java analogy: a BlockingQueue<T> with capacity 1.
	//   Java:   BlockingQueue<Signal> queue = new LinkedBlockingQueue<>(1);
	//   Go:     sigChan := make(chan os.Signal, 1)
	//
	// make(chan os.Signal, 1) creates a BUFFERED channel with capacity 1.
	// This means one signal can be sent without blocking the sender.
	//
	// signal.Notify tells the OS: "when SIGINT (Ctrl+C) or SIGTERM arrives,
	// send it to this channel instead of killing the process."
	//
	sigChan := make(chan os.Signal, 1)
	signal.Notify(sigChan, syscall.SIGINT, syscall.SIGTERM)

	// ─── GOROUTINES ─────────────────────────────────────────────────────
	//
	// A goroutine is a lightweight thread managed by the Go runtime.
	// `go func() { ... }()` starts a new goroutine — like Java's:
	//   new Thread(() -> { ... }).start();
	//
	// But goroutines are MUCH cheaper than OS threads:
	//   - Java thread: ~1MB stack, ~1ms to create
	//   - Go goroutine: ~4KB stack (grows dynamically), ~1μs to create
	//
	// You can have millions of goroutines; you can't have millions of Java threads.
	// This is why Go is popular for servers — each request gets its own goroutine.
	//
	// Here we run the HTTP server in a goroutine so main() can wait for
	// the shutdown signal on sigChan.
	//
	go func() {
		addr := fmt.Sprintf(":%s", port)
		log.Printf("Listening on http://localhost%s", addr)
		if err := http.ListenAndServe(addr, mux); err != nil {
			log.Fatalf("HTTP server error: %v", err)
		}
	}()

	// ─── BLOCKING RECEIVE ───────────────────────────────────────────────
	//
	// <-sigChan BLOCKS until a value is received from the channel.
	// This is like Java's queue.take() — the goroutine sleeps until
	// a signal arrives.
	//
	// When the user presses Ctrl+C, the OS sends SIGINT, which gets
	// forwarded to sigChan, unblocking this line. Then main() continues
	// to the deferred engine.Free() and exits cleanly.
	//
	sig := <-sigChan
	log.Printf("Received signal %v, shutting down...", sig)

	// Deferred engine.Free() runs automatically here when main() returns.
}
