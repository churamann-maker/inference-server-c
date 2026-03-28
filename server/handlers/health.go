// Package handlers contains HTTP request handlers for the REST API.
//
// === GO HTTP HANDLERS FOR JAVA DEVELOPERS ===
//
// In Java (Spring Boot), you annotate methods:
//   @GetMapping("/health")
//   public ResponseEntity<Map<String, String>> health() { ... }
//
// In Go, an HTTP handler is any function with this signature:
//   func(w http.ResponseWriter, r *http.Request)
//
// - `w` is where you WRITE the response (like Java's HttpServletResponse)
// - `r` is the incoming request (like Java's HttpServletRequest)
//
// There are no annotations, no dependency injection, no magic. You explicitly
// register handlers with routes in main.go:
//   http.HandleFunc("/api/v1/health", handlers.Health(engine))
//
// This explicitness is a core Go philosophy: "prefer boring, obvious code
// over clever, magical code."
//
package handlers

import (
	"encoding/json"
	"net/http"

	"fitos-inference-server/server/bridge"
)

// ─── CLOSURES FOR DEPENDENCY INJECTION ──────────────────────────────────────
//
// Java uses constructor injection or @Autowired to pass dependencies to handlers.
// Go uses CLOSURES — a function that returns a function, capturing dependencies
// in the outer function's scope.
//
//   Java:
//     @RestController
//     class HealthController {
//         private final Engine engine;
//         HealthController(Engine engine) { this.engine = engine; }
//         @GetMapping("/health") ResponseEntity<?> health() { ... use engine ... }
//     }
//
//   Go:
//     func Health(engine *bridge.Engine) http.HandlerFunc {
//         return func(w http.ResponseWriter, r *http.Request) {
//             ... use engine — it's "captured" from the outer scope ...
//         }
//     }
//
// The inner function "closes over" the engine variable — hence "closure."
// Every time the handler is called, it has access to the same engine instance.
// ─────────────────────────────────────────────────────────────────────────────

// HealthResponse is the JSON body returned by the health endpoint.
type HealthResponse struct {
	Status      string `json:"status"`
	EngineEcho  string `json:"engineEcho,omitempty"`
	EngineError string `json:"engineError,omitempty"`
}

// Health returns an http.HandlerFunc that checks engine liveness.
//
// http.HandlerFunc is a TYPE — it's a function type that implements the
// http.Handler INTERFACE. In Go, any type can implement an interface by
// having the right methods. http.HandlerFunc has a ServeHTTP method that
// just calls itself. This lets plain functions be used as handlers.
//
// Java analogy: it's like a SAM interface (Single Abstract Method) —
// similar to how a lambda can implement Runnable or Callable.
//
func Health(engine *bridge.Engine) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		// ─── METHOD CHECK ───────────────────────────────────────────
		// Go's standard library doesn't route by HTTP method automatically
		// (unlike Spring's @GetMapping). We check it ourselves.
		// In Phase 6, we might switch to a router library like chi or gorilla/mux.
		if r.Method != http.MethodGet {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}

		resp := HealthResponse{Status: "ok"}

		// Call the C engine's echo function to verify the bridge is alive.
		echoResult, err := engine.Echo("health-check")
		if err != nil {
			resp.Status = "degraded"
			resp.EngineError = err.Error()
		} else {
			resp.EngineEcho = echoResult
		}

		// ─── JSON RESPONSE ──────────────────────────────────────────
		// w.Header().Set() — set response headers BEFORE calling w.Write()
		// or w.WriteHeader(). Once you write the body, headers are sent
		// and can't be changed. Same as Java's response.setContentType().
		//
		// json.NewEncoder(w).Encode(resp) — serializes the struct to JSON
		// and writes it directly to the response writer. Like Jackson's
		// objectMapper.writeValue(outputStream, object).
		//
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(resp)
	}
}
