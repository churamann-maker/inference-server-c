package handlers

import (
	"encoding/json"
	"net/http"

	"fitos-inference-server/server/bridge"
)

// CompleteRequest is the JSON body for the completion endpoint.
type CompleteRequest struct {
	Prompt    string `json:"prompt"`
	MaxTokens int    `json:"maxTokens,omitempty"`
}

// CompleteResponse is the JSON body returned by the completion endpoint.
type CompleteResponse struct {
	Text  string `json:"text"`
	Error string `json:"error,omitempty"`
}

// Complete returns an http.HandlerFunc that runs text-only inference.
// This is a Phase 2 test endpoint — it will be replaced by the full
// meal analysis endpoint in Phase 3.
func Complete(engine *bridge.Engine) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}

		// Parse the JSON request body.
		//
		// json.NewDecoder(r.Body).Decode(&req) reads the HTTP body and
		// deserializes it into the struct. Like Jackson's readValue().
		//
		// The & operator takes the ADDRESS of req — Decode needs a pointer
		// so it can modify req's fields. Without &, Go would pass a copy
		// and the original req would remain empty.
		var req CompleteRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, "invalid JSON body", http.StatusBadRequest)
			return
		}

		if req.Prompt == "" {
			http.Error(w, "prompt is required", http.StatusBadRequest)
			return
		}

		if req.MaxTokens <= 0 {
			req.MaxTokens = 128
		}

		// Call the C engine via cgo bridge
		text, err := engine.Complete(req.Prompt, req.MaxTokens)
		if err != nil {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusInternalServerError)
			json.NewEncoder(w).Encode(CompleteResponse{Error: err.Error()})
			return
		}

		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(CompleteResponse{Text: text})
	}
}
