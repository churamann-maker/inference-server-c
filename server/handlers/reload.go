package handlers

import (
	"encoding/json"
	"net/http"

	"fitos-inference-server/server/bridge"
)

// ReloadLoRARequest is the JSON body for the reload endpoint.
type ReloadLoRARequest struct {
	LoRAPath string `json:"loraPath"` // Path to the new LoRA GGUF file (empty = remove)
}

// ReloadLoRAResponse is the JSON body returned by the reload endpoint.
type ReloadLoRAResponse struct {
	Status  string `json:"status"`
	Message string `json:"message,omitempty"`
	Error   string `json:"error,omitempty"`
}

// ReloadLoRA returns an http.HandlerFunc that hot-swaps the LoRA adapter.
//
// POST /api/v1/reload-lora
// Body: {"loraPath": "models/adapters/nutrition-v1.gguf"}
//
// This endpoint is intended for admin use — in Phase 6, it will be
// protected by an API key (not Cognito JWT, since it's an ops action).
//
// The reload operation:
//   1. Drains in-flight inference requests (pthread write lock)
//   2. Loads the new adapter from the GGUF file
//   3. Applies it to the model context
//   4. Frees the old adapter
//   5. Resumes inference with the new adapter
//
// If the load fails, the previous adapter remains active — no downtime.
//
func ReloadLoRA(engine *bridge.Engine) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}

		var req ReloadLoRARequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, "invalid JSON body", http.StatusBadRequest)
			return
		}

		err := engine.ReloadLoRA(req.LoRAPath)
		if err != nil {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusInternalServerError)
			json.NewEncoder(w).Encode(ReloadLoRAResponse{
				Status: "error",
				Error:  err.Error(),
			})
			return
		}

		msg := "adapter loaded: " + req.LoRAPath
		if req.LoRAPath == "" {
			msg = "adapter removed (base model only)"
		}

		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(ReloadLoRAResponse{
			Status:  "ok",
			Message: msg,
		})
	}
}
