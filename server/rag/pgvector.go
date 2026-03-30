// Package rag provides the RAG (Retrieval-Augmented Generation) pipeline
// for grounding model output in USDA nutrition data.
//
// === RAG FOR JAVA DEVELOPERS ===
//
// RAG is a pattern where you:
//   1. Use a model to generate initial output (food identification)
//   2. RETRIEVE factual data from a database to ground the output
//   3. AUGMENT the final response with the retrieved facts
//
// Why RAG? Moondream2 is a 1.86B parameter model. It identifies foods well
// but hallucinates calorie/macro numbers. USDA FoodData Central has ground-truth
// nutrition data for ~2,500 foods. We use vector similarity search to match
// model-identified foods to the closest USDA entry, then use USDA's macros.
//
// Java analogy: like using Elasticsearch to retrieve product details after
// a search query, rather than generating product specs from a language model.
//
// === PGVECTOR ===
//
// pgvector is a PostgreSQL extension that adds:
//   - vector(N) column type for storing N-dimensional float vectors
//   - <=> operator for cosine distance (lower = more similar)
//   - IVFFlat index for approximate nearest-neighbor search
//
// The query pattern:
//   SELECT * FROM usda_foods ORDER BY embedding <=> $1 LIMIT 3
//   → finds the 3 foods whose embeddings are most similar to the query vector
//
// Java analogy: like a JPA query with a custom distance function, but the
// "distance" is cosine similarity in a 384-dimensional embedding space.
//
package rag

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/jackc/pgx/v5"
)

// USDAMatch represents a matched food item from the USDA database.
type USDAMatch struct {
	FdcID          int
	Description    string
	Category       string
	CalPer100g     float64
	ProteinPer100g float64
	CarbPer100g    float64
	FatPer100g     float64
	FiberPer100g   float64
	SugarPer100g   float64
	Similarity     float64 // 1.0 = identical, 0.0 = orthogonal
}

// Client handles RAG queries against the pgvector database.
//
// GO STRUCT WITH DEPENDENCIES:
//   In Java, you'd use @Autowired or constructor injection to wire
//   the DataSource and HTTP client. In Go, we just store them as fields
//   and pass them during construction. No framework magic.
//
type Client struct {
	conn         *pgx.Conn
	embedURL     string     // URL of the embedding sidecar (e.g., "http://localhost:8081/embed")
	httpClient   *http.Client
}

// NewClient creates a RAG client connected to PostgreSQL and the embedding service.
//
// connStr: PostgreSQL connection string (e.g., "postgres://fitos:fitos_dev@localhost:5432/fitos")
// embedURL: URL of the Python embedding sidecar
//
func NewClient(ctx context.Context, connStr string, embedURL string) (*Client, error) {
	conn, err := pgx.Connect(ctx, connStr)
	if err != nil {
		return nil, fmt.Errorf("failed to connect to PostgreSQL: %w", err)
	}

	// Verify connection
	if err := conn.Ping(ctx); err != nil {
		conn.Close(ctx)
		return nil, fmt.Errorf("PostgreSQL ping failed: %w", err)
	}

	return &Client{
		conn:     conn,
		embedURL: embedURL,
		httpClient: &http.Client{
			Timeout: 10 * time.Second,
		},
	}, nil
}

// Close releases the database connection.
func (c *Client) Close(ctx context.Context) {
	if c.conn != nil {
		c.conn.Close(ctx)
	}
}

// embedText calls the Python embedding sidecar to get a 384-dim vector.
//
// HTTP CLIENT IN GO:
//   Go's standard http.Client is production-quality — no need for Apache HttpClient
//   or OkHttp. It handles connection pooling, timeouts, and retries.
//
//   The pattern: build a request, send it, read the response, parse JSON.
//   Same as Java's HttpClient (Java 11+), but with less boilerplate.
//
func (c *Client) embedText(text string) ([]float32, error) {
	reqBody, _ := json.Marshal(map[string]string{"text": text})

	resp, err := c.httpClient.Post(c.embedURL, "application/json", bytes.NewReader(reqBody))
	if err != nil {
		return nil, fmt.Errorf("embedding request failed: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("embedding service returned %d: %s", resp.StatusCode, string(body))
	}

	var result struct {
		Embedding []float32 `json:"embedding"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return nil, fmt.Errorf("failed to decode embedding response: %w", err)
	}

	return result.Embedding, nil
}

// QueryFood finds the closest USDA food match for a given food name.
//
// THE RAG QUERY FLOW:
//   1. Embed the food name: "grilled chicken breast" → [0.12, -0.45, ...]
//   2. Query pgvector: find the 3 closest USDA entries by cosine similarity
//   3. Return the best match (highest similarity above threshold)
//
// The <=> operator computes cosine DISTANCE (not similarity).
//   distance = 1 - similarity
//   So we compute similarity as: 1 - (embedding <=> query_vector)
//
// We return the top match if its similarity is above 0.3 (very lenient threshold).
// Phase 4 focuses on getting the pipeline working; accuracy tuning comes later.
//
func (c *Client) QueryFood(ctx context.Context, foodName string) (*USDAMatch, error) {
	// Step 1: Embed the food name
	embedding, err := c.embedText(foodName)
	if err != nil {
		return nil, fmt.Errorf("failed to embed '%s': %w", foodName, err)
	}

	// Format embedding as pgvector string: "[0.1,0.2,0.3,...]"
	embStr := formatVector(embedding)

	// Step 2: Query pgvector for nearest matches
	//
	// SQL PARAMETERIZATION:
	//   $1 is a parameterized query placeholder (like ? in JDBC PreparedStatement).
	//   pgx handles type conversion and SQL injection prevention automatically.
	//   The ::vector cast tells PostgreSQL to interpret the string as a vector.
	//
	row := c.conn.QueryRow(ctx, `
		SELECT fdc_id, description, category,
		       calories_per_100g, protein_per_100g, carb_per_100g, fat_per_100g,
		       fiber_per_100g, sugar_per_100g,
		       1 - (embedding <=> $1::vector) AS similarity
		FROM usda_foods
		ORDER BY embedding <=> $1::vector
		LIMIT 1
	`, embStr)

	var match USDAMatch
	var category *string // nullable column
	err = row.Scan(
		&match.FdcID, &match.Description, &category,
		&match.CalPer100g, &match.ProteinPer100g, &match.CarbPer100g, &match.FatPer100g,
		&match.FiberPer100g, &match.SugarPer100g,
		&match.Similarity,
	)
	if err != nil {
		return nil, fmt.Errorf("pgvector query failed: %w", err)
	}

	if category != nil {
		match.Category = *category
	}

	// Similarity threshold — reject poor matches
	if match.Similarity < 0.3 {
		return nil, fmt.Errorf("no good USDA match for '%s' (best similarity: %.2f)", foodName, match.Similarity)
	}

	return &match, nil
}

// formatVector converts a float32 slice to pgvector string format.
func formatVector(v []float32) string {
	var sb strings.Builder
	sb.WriteByte('[')
	for i, f := range v {
		if i > 0 {
			sb.WriteByte(',')
		}
		fmt.Fprintf(&sb, "%f", f)
	}
	sb.WriteByte(']')
	return sb.String()
}

// DefaultConnStr returns the PostgreSQL connection string from env vars or defaults.
func DefaultConnStr() string {
	host := envOrDefault("PG_HOST", "localhost")
	port := envOrDefault("PG_PORT", "5432")
	db := envOrDefault("PG_DB", "fitos")
	user := envOrDefault("PG_USER", "fitos")
	password := envOrDefault("PG_PASSWORD", "fitos_dev")
	return fmt.Sprintf("postgres://%s:%s@%s:%s/%s", user, password, host, port, db)
}

// DefaultEmbedURL returns the embedding service URL from env or default.
func DefaultEmbedURL() string {
	return envOrDefault("EMBED_URL", "http://localhost:8081/embed")
}

// StoreFeedback inserts a DPO preference pair into the dpo_feedback table.
// Returns the auto-generated row ID.
func (c *Client) StoreFeedback(ctx context.Context, userID, imageS3Key string,
	acceptedJSON, rejectedJSON []byte, userContext string) (int, error) {

	var id int
	err := c.conn.QueryRow(ctx, `
		INSERT INTO dpo_feedback (user_id, image_s3_key, accepted_json, rejected_json, user_context)
		VALUES ($1, $2, $3::jsonb, $4::jsonb, $5)
		RETURNING id
	`, userID, nilIfEmpty(imageS3Key), acceptedJSON, nilIfEmptyBytes(rejectedJSON), nilIfEmpty(userContext)).Scan(&id)
	if err != nil {
		return 0, fmt.Errorf("failed to insert feedback: %w", err)
	}
	return id, nil
}

func nilIfEmpty(s string) *string {
	if s == "" {
		return nil
	}
	return &s
}

func nilIfEmptyBytes(b []byte) []byte {
	if len(b) == 0 {
		return nil
	}
	return b
}

func envOrDefault(key, defaultVal string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return defaultVal
}
