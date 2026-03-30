-- ─── FitOS RAG Schema ─────────────────────────────────────────────────────
--
-- Phase 4: PostgreSQL + pgvector for nutrition data grounding.
--
-- === SQL CONCEPTS FOR JAVA DEVELOPERS ===
--
-- CREATE EXTENSION:
--   PostgreSQL extensions are like Java libraries — they add functionality
--   to the database. pgvector adds the `vector` data type and similarity
--   search operators. "IF NOT EXISTS" makes it idempotent (safe to re-run).
--
-- vector(384):
--   A column that stores a 384-dimensional float vector. This is where
--   the sentence-transformer embedding of each food description lives.
--   384 dimensions because we use all-MiniLM-L6-v2 (a small, fast model
--   that produces 384-dim embeddings).
--
-- IVFFlat INDEX:
--   Inverted File Flat index — an approximate nearest-neighbor (ANN) index.
--   Without it, every query would scan ALL rows (exact but slow).
--   IVFFlat clusters vectors into "lists" (like hash buckets). At query time,
--   it only searches the closest clusters, trading a tiny bit of accuracy
--   for massive speed improvement.
--
--   lists = 100: number of clusters. Rule of thumb: sqrt(n_rows).
--   For 2,500 USDA foods, sqrt(2500) = 50. We use 100 for safety margin.
--
--   vector_cosine_ops: use cosine similarity (not L2 distance).
--   Cosine similarity measures the angle between vectors, ignoring magnitude.
--   "chicken breast" and "Chicken Breast" will have similar angles even if
--   their embedding magnitudes differ slightly.
--
--   Java analogy: like a HashMap that groups similar keys together for
--   faster lookup, but for high-dimensional vectors instead of hash codes.
-- ─────────────────────────────────────────────────────────────────────────────

CREATE EXTENSION IF NOT EXISTS vector;

-- ─── USDA Foods Table ───────────────────────────────────────────────────────
--
-- Each row is one food item from USDA FoodData Central (Foundation Foods).
-- The embedding column enables semantic search: "grilled chicken" matches
-- "Chicken, broilers or fryers, breast, meat only, cooked, roasted"
-- even though the strings look very different.
--
-- Macros are stored per 100g (standard USDA format). The Go server scales
-- these by the model's estimated portion size at query time.
--
CREATE TABLE IF NOT EXISTS usda_foods (
    id                  SERIAL PRIMARY KEY,
    fdc_id              INTEGER UNIQUE NOT NULL,   -- USDA FoodData Central ID
    description         TEXT NOT NULL,              -- e.g., "Chicken, breast, roasted"
    category            TEXT,                       -- e.g., "Poultry Products"
    calories_per_100g   REAL NOT NULL,
    protein_per_100g    REAL NOT NULL,
    carb_per_100g       REAL NOT NULL,
    fat_per_100g        REAL NOT NULL,
    fiber_per_100g      REAL DEFAULT 0,
    sugar_per_100g      REAL DEFAULT 0,
    embedding           vector(384) NOT NULL        -- all-MiniLM-L6-v2 embedding
);

-- IVFFlat index for fast approximate nearest-neighbor search.
-- IMPORTANT: This index must be created AFTER data is inserted.
-- IVFFlat needs existing data to build its clusters. Creating it on an
-- empty table produces a useless index. The seed script handles this.
--
-- We still define it here so the schema is self-documenting, but the
-- seed script will DROP and re-CREATE it after inserting data.

-- CREATE INDEX ON usda_foods USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
-- ^ Commented out — created by seed script after data insertion.

-- ─── DPO Feedback Table (Phase 5) ──────────────────────────────────────────
--
-- Stores user accept/reject pairs for DPO (Direct Preference Optimization)
-- fine-tuning. When a user corrects a meal analysis, we store both the
-- accepted version and the rejected version. These pairs are used to
-- train LoRA adapters that improve the model over time.
--
-- JSONB: PostgreSQL's binary JSON type. More efficient than TEXT for
-- querying JSON fields. Stores the full MealAnalysis response.
--
-- Java analogy: like storing a serialized Java object (Jackson JSON)
-- in a database column, but with the ability to query inside it.
--
CREATE TABLE IF NOT EXISTS dpo_feedback (
    id              SERIAL PRIMARY KEY,
    user_id         TEXT NOT NULL,
    image_s3_key    TEXT,                          -- S3 path to the original image
    accepted_json   JSONB NOT NULL,                -- The analysis the user accepted
    rejected_json   JSONB,                         -- The analysis the user rejected (NULL if first attempt)
    user_context    TEXT,                           -- Optional user correction text
    created_at      TIMESTAMPTZ DEFAULT NOW()
);
