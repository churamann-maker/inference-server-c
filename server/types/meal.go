// Package types defines the data structures shared across the server.
//
// === GO STRUCT TAGS FOR JAVA DEVELOPERS ===
//
// Go structs can have "tags" — metadata strings attached to fields.
// The most common tag is `json:"fieldName"` which controls JSON serialization:
//
//   Go:    TotalCalories int `json:"totalCalories"`
//   Java:  @JsonProperty("totalCalories") int totalCalories;
//
// `omitempty` means "don't include this field in JSON if it's the zero value"
// (0 for ints, "" for strings, false for bools, nil for pointers).
//   Go:    AnalysisID string `json:"analysisId,omitempty"`
//   Java:  @JsonInclude(Include.NON_EMPTY) String analysisId;
//
package types

// MealAnalysisItem matches the frontend's MealAnalysisItem TypeScript interface.
// See: fitness-app-web/src/api/client.ts lines 136-142
type MealAnalysisItem struct {
	Name              string  `json:"name"`
	EstimatedCalories int     `json:"estimatedCalories"`
	ProteinG          float64 `json:"proteinG"`
	CarbG             float64 `json:"carbG"`
	FatG              float64 `json:"fatG"`
}

// MealAnalysis matches the frontend's MealAnalysis TypeScript interface.
// See: fitness-app-web/src/api/client.ts lines 144-156
type MealAnalysis struct {
	AnalysisID            string             `json:"analysisId,omitempty"`
	Description           string             `json:"description"`
	Items                 []MealAnalysisItem `json:"items"`
	TotalCalories         int                `json:"totalCalories"`
	TotalProteinG         float64            `json:"totalProteinG"`
	TotalCarbG            float64            `json:"totalCarbG"`
	TotalFatG             float64            `json:"totalFatG"`
	AnalysisAttemptNumber int                `json:"analysisAttemptNumber,omitempty"`
	MaxAnalysisAttempts   int                `json:"maxAnalysisAttempts,omitempty"`
	CanRetryWithContext   bool               `json:"canRetryWithContext,omitempty"`
	AppliedUserContext    string             `json:"appliedUserContext,omitempty"`
}
