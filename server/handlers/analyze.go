package handlers

import (
	"context"
	"encoding/json"
	"io"
	"log"
	"math"
	"net/http"
	"regexp"
	"strconv"
	"strings"

	"fitos-inference-server/server/bridge"
	"fitos-inference-server/server/rag"
	"fitos-inference-server/server/types"
)

// ─── MULTIPART FORM DATA FOR JAVA DEVELOPERS ──────────────────────────────
//
// When a browser or mobile app uploads a file, it uses "multipart/form-data"
// encoding. This is different from JSON — the HTTP body contains multiple
// "parts" separated by a boundary string, each with its own Content-Type.
//
// Java (Spring):
//   @PostMapping("/analyze")
//   public MealAnalysis analyze(@RequestParam("image") MultipartFile image,
//                                @RequestParam("prompt") String prompt) { ... }
//
// Go (standard library):
//   r.ParseMultipartForm(maxMemory)
//   file, header, err := r.FormFile("image")
//   prompt := r.FormValue("prompt")
//
// The Go standard library handles parsing the multipart encoding, extracting
// files into memory (or temp files if they exceed maxMemory), and providing
// a simple API to access them. No Spring Boot magic needed.
// ─────────────────────────────────────────────────────────────────────────────

// maxImageSize limits uploaded images to 10MB.
const maxImageSize = 10 << 20 // 10 MB

// defaultAnalyzePrompt uses the Vicuna chat template for Moondream2.
//
// Phase 4 update: the prompt now asks for a structured format that's easier
// to parse. Each food item should be on its own line with a portion estimate.
// The model output will be parsed by parseFoodItems() below.
//
const defaultAnalyzePrompt = `A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions.
USER: <__media__>
List every food item visible in this meal photo. For each item, state the food name and estimated portion in grams on a single line, like:
- grilled chicken breast, 150g
- brown rice, 200g
- steamed broccoli, 100g
Be specific about the food. Only list items you can clearly identify.
ASSISTANT:`

// portionRegex matches patterns like "150g", "150 g", "150 grams"
var portionRegex = regexp.MustCompile(`(\d+)\s*(?:g(?:rams?)?)\b`)

// parseFoodItems extracts food names and portion sizes from the model's text output.
//
// === TEXT PARSING IN GO vs JAVA ===
//
// In Java, you might use Pattern/Matcher or a library like Apache Commons.
// Go's regexp package is similar to Java's java.util.regex, but uses RE2
// syntax (guaranteed linear-time matching, no backtracking catastrophes).
//
// Our parsing strategy is deliberately simple — split by lines, look for
// bullet points or dashes, extract the food name and gram weight.
// The model's output is unpredictable, so we err on the side of extracting
// something rather than failing silently.
//
// Example input:
//   "- grilled chicken breast, 150g\n- brown rice, 200g\n- steamed broccoli, 100g"
//
// Example output:
//   [{"name": "grilled chicken breast", "portionG": 150},
//    {"name": "brown rice", "portionG": 200},
//    {"name": "steamed broccoli", "portionG": 100}]
//
type parsedFoodItem struct {
	Name     string
	PortionG float64
}

func parseFoodItems(modelOutput string) []parsedFoodItem {
	var items []parsedFoodItem

	// First, try to parse line-by-line (bulleted list format)
	lines := strings.Split(modelOutput, "\n")
	for _, line := range lines {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}

		// Check if this line is a bullet point or numbered item
		isBullet := false
		cleaned := line
		if len(cleaned) > 1 && (cleaned[0] == '-' || cleaned[0] == '*') {
			cleaned = strings.TrimSpace(cleaned[1:])
			isBullet = true
		}
		if len(cleaned) > 2 && cleaned[0] >= '0' && cleaned[0] <= '9' && (cleaned[1] == '.' || cleaned[1] == ')') {
			cleaned = strings.TrimSpace(cleaned[2:])
			isBullet = true
		}

		if isBullet {
			// Parse this bullet item directly
			if item := parseSingleFoodEntry(cleaned); item != nil {
				items = append(items, *item)
			}
			continue
		}

		// Not a bullet — try to extract food items from a sentence.
		// Models sometimes output: "The items are grilled chicken, rice, and broccoli."
		// Strategy: split on commas and "and", then try each fragment.
		items = append(items, parseSentenceForFoods(line)...)
	}

	return items
}

// parseSingleFoodEntry parses one food item entry like "grilled chicken breast, 150g"
func parseSingleFoodEntry(text string) *parsedFoodItem {
	text = strings.TrimSpace(text)
	if len(text) < 2 {
		return nil
	}

	portionG := 100.0
	matches := portionRegex.FindStringSubmatch(text)
	if len(matches) >= 2 {
		if g, err := strconv.ParseFloat(matches[1], 64); err == nil && g > 0 {
			portionG = g
		}
	}

	name := text
	if idx := portionRegex.FindStringIndex(text); idx != nil {
		name = text[:idx[0]]
	}
	name = strings.TrimRight(name, " ,-(")
	name = strings.TrimSpace(name)

	if len(name) < 2 || isNonFoodText(name) {
		return nil
	}

	return &parsedFoodItem{Name: name, PortionG: portionG}
}

// parseSentenceForFoods extracts food items from a natural language sentence.
//
// Handles patterns like:
//   "The bowl contains grilled chicken, steamed broccoli, and edamame."
//   "I can see rice, beans, and avocado."
//
// Strategy: strip common preamble phrases, then split on ", " and " and ".
//
func parseSentenceForFoods(sentence string) []parsedFoodItem {
	var items []parsedFoodItem

	lower := strings.ToLower(sentence)

	// Skip non-food sentences entirely
	if isNonFoodText(sentence) {
		return nil
	}

	// Strip common preamble patterns
	// "The food items in the bowl are X, Y, and Z."
	// "I can see X, Y, and Z."
	preambles := []string{
		"the food items in the bowl are ",
		"the food items are ",
		"the items are ",
		"the items in the bowl are ",
		"i can see ",
		"the bowl contains ",
		"the meal consists of ",
		"the meal includes ",
		"this meal contains ",
		"visible items include ",
		"the image shows ",
	}

	text := sentence
	for _, p := range preambles {
		if idx := strings.Index(lower, p); idx >= 0 {
			text = sentence[idx+len(p):]
			break
		}
	}

	// Remove trailing period
	text = strings.TrimRight(text, ".")
	text = strings.TrimSpace(text)

	if len(text) < 2 {
		return nil
	}

	// Split on ", and " first, then ", ", then " and "
	text = strings.ReplaceAll(text, ", and ", ", ")
	text = strings.ReplaceAll(text, " and ", ", ")
	parts := strings.Split(text, ", ")

	for _, part := range parts {
		if item := parseSingleFoodEntry(part); item != nil {
			items = append(items, *item)
		}
	}

	return items
}

// isNonFoodText returns true if the text looks like a non-food sentence
func isNonFoodText(text string) bool {
	lower := strings.ToLower(text)
	skipWords := []string{"sorry", "cannot", "don't", "unable", "photo", "unfortunately"}
	for _, w := range skipWords {
		if strings.Contains(lower, w) {
			return true
		}
	}
	return false
}

// Analyze returns an http.HandlerFunc that accepts a meal photo and returns
// the model's analysis with USDA-grounded macros.
//
// Phase 4 flow:
//   1. Receive image via multipart form
//   2. Call vision model → raw text listing foods + portions
//   3. Parse text into (food name, portion) pairs
//   4. For each food: embed name → pgvector → USDA match → macros per 100g
//   5. Scale macros by estimated portion → per-item macros
//   6. Assemble MealAnalysis JSON (same schema as Bedrock response)
//
// The ragClient parameter is optional (nil = skip RAG, return raw model output).
// This preserves Phase 3 behavior when the database isn't available.
//
func Analyze(engine *bridge.Engine, ragClient *rag.Client) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}

		if err := r.ParseMultipartForm(maxImageSize); err != nil {
			http.Error(w, "failed to parse multipart form: "+err.Error(), http.StatusBadRequest)
			return
		}

		file, header, err := r.FormFile("image")
		if err != nil {
			http.Error(w, "missing 'image' field in form data", http.StatusBadRequest)
			return
		}
		defer file.Close()

		if header.Size > maxImageSize {
			http.Error(w, "image too large (max 10MB)", http.StatusRequestEntityTooLarge)
			return
		}

		imageData, err := io.ReadAll(file)
		if err != nil {
			http.Error(w, "failed to read image data", http.StatusInternalServerError)
			return
		}

		prompt := r.FormValue("prompt")
		if prompt == "" {
			prompt = defaultAnalyzePrompt
		}

		// ─── Step 1: Call the vision model ──────────────────────────────
		result, err := engine.AnalyzeImage(imageData, prompt)
		if err != nil {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusInternalServerError)
			json.NewEncoder(w).Encode(map[string]string{
				"error": "image analysis failed: " + err.Error(),
			})
			return
		}

		log.Printf("Model output: %s", result)

		// ─── Step 2: Parse food items from model output ─────────────────
		parsed := parseFoodItems(result)

		// ─── Step 3: RAG grounding ──────────────────────────────────────
		//
		// For each parsed food item, query pgvector for the nearest USDA
		// match and compute macros scaled by the estimated portion.
		//
		// If ragClient is nil (database not available), we skip this step
		// and return the raw model output as the description only.
		// This graceful degradation means the server works without a database.
		//
		// CONTEXT PARAMETER:
		//   Go uses context.Context for cancellation and timeouts, passed as
		//   the first parameter to functions that do I/O. It's like Java's
		//   CompletionStage or the ExecutorService pattern — but more explicit.
		//   r.Context() gives us a context that's cancelled if the HTTP client
		//   disconnects. If the client walks away mid-request, our database
		//   queries stop too.
		//
		analysis := types.MealAnalysis{
			Description: strings.TrimSpace(result),
			Items:       []types.MealAnalysisItem{},
		}

		if ragClient != nil && len(parsed) > 0 {
			ctx := r.Context()

			for _, food := range parsed {
				item, err := groundFoodItem(ctx, ragClient, food)
				if err != nil {
					log.Printf("RAG lookup failed for '%s': %v", food.Name, err)
					// Still include the item with zero macros rather than
					// dropping it entirely — the user can see what was identified
					item = &types.MealAnalysisItem{
						Name:              food.Name,
						EstimatedCalories: 0,
					}
				}
				analysis.Items = append(analysis.Items, *item)
			}

			// Sum totals
			for _, item := range analysis.Items {
				analysis.TotalCalories += item.EstimatedCalories
				analysis.TotalProteinG += item.ProteinG
				analysis.TotalCarbG += item.CarbG
				analysis.TotalFatG += item.FatG
			}
		}

		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(analysis)
	}
}

// groundFoodItem queries pgvector for the nearest USDA match and computes
// scaled macros based on the estimated portion size.
//
// SCALING FORMULA:
//   USDA stores macros per 100g. If the model estimates 150g of chicken:
//     calories = (calories_per_100g / 100) × 150
//     protein  = (protein_per_100g  / 100) × 150
//   This is simple proportional scaling — same as reading a nutrition label
//   and multiplying by servings.
//
func groundFoodItem(ctx context.Context, ragClient *rag.Client, food parsedFoodItem) (*types.MealAnalysisItem, error) {
	match, err := ragClient.QueryFood(ctx, food.Name)
	if err != nil {
		return nil, err
	}

	scale := food.PortionG / 100.0

	return &types.MealAnalysisItem{
		Name:              food.Name,
		EstimatedCalories: int(math.Round(match.CalPer100g * scale)),
		ProteinG:          math.Round(match.ProteinPer100g*scale*10) / 10,
		CarbG:             math.Round(match.CarbPer100g*scale*10) / 10,
		FatG:              math.Round(match.FatPer100g*scale*10) / 10,
	}, nil
}
