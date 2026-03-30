package handlers

import (
	"encoding/json"
	"log"
	"net/http"

	"fitos-inference-server/server/rag"
)

// FeedbackRequest is the JSON body for submitting DPO feedback.
//
// === DPO (DIRECT PREFERENCE OPTIMIZATION) FOR JAVA DEVELOPERS ===
//
// DPO is a fine-tuning technique where the model learns from user preferences.
// When a user says "this analysis is wrong" and corrects it, we store:
//   - accepted: the version the user approved (their correction)
//   - rejected: the version the user rejected (the original model output)
//
// Later, dpo/train_lora.py reads these pairs and trains a LoRA adapter
// that makes the model prefer outputs similar to "accepted" and avoid
// outputs similar to "rejected."
//
// Java analogy: like an A/B test result. The user picks version A over B.
// We collect thousands of these preferences and retrain the model to
// consistently produce A-like outputs.
//
type FeedbackRequest struct {
	UserID       string          `json:"userId"`
	ImageS3Key   string          `json:"imageS3Key,omitempty"`
	AcceptedJSON json.RawMessage `json:"acceptedJson"` // The analysis the user accepted
	RejectedJSON json.RawMessage `json:"rejectedJson"` // The analysis the user rejected (may be null)
	UserContext  string          `json:"userContext,omitempty"` // Optional correction text
}

// FeedbackResponse is the JSON body returned after storing feedback.
type FeedbackResponse struct {
	Status string `json:"status"`
	ID     int    `json:"id,omitempty"`
	Error  string `json:"error,omitempty"`
}

// Feedback returns an http.HandlerFunc that stores DPO preference pairs.
//
// POST /api/v1/feedback
// Body: {"userId": "...", "acceptedJson": {...}, "rejectedJson": {...}}
//
// The ragClient is used to access the database connection. If nil (DB
// unavailable), feedback is rejected with a 503 Service Unavailable.
//
func Feedback(ragClient *rag.Client) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}

		if ragClient == nil {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusServiceUnavailable)
			json.NewEncoder(w).Encode(FeedbackResponse{
				Status: "error",
				Error:  "database not available",
			})
			return
		}

		var req FeedbackRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, "invalid JSON body", http.StatusBadRequest)
			return
		}

		if req.UserID == "" {
			http.Error(w, "userId is required", http.StatusBadRequest)
			return
		}
		if len(req.AcceptedJSON) == 0 {
			http.Error(w, "acceptedJson is required", http.StatusBadRequest)
			return
		}

		// Store the feedback in the dpo_feedback table
		id, err := ragClient.StoreFeedback(r.Context(), req.UserID, req.ImageS3Key,
			req.AcceptedJSON, req.RejectedJSON, req.UserContext)
		if err != nil {
			log.Printf("Failed to store feedback: %v", err)
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusInternalServerError)
			json.NewEncoder(w).Encode(FeedbackResponse{
				Status: "error",
				Error:  "failed to store feedback",
			})
			return
		}

		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(FeedbackResponse{
			Status: "ok",
			ID:     id,
		})
	}
}
