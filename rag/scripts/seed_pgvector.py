#!/usr/bin/env python3
"""
seed_pgvector.py — Download USDA FoodData Central, embed, insert into pgvector.

=== RAG SEEDING PIPELINE ===

This script does three things:
  1. Downloads USDA FoodData Central Foundation Foods (JSON)
  2. Embeds each food description using all-MiniLM-L6-v2 (384-dim)
  3. Inserts into PostgreSQL with pgvector

The embedding model (all-MiniLM-L6-v2) is a sentence-transformer:
  - Input: text string (e.g., "Chicken, breast, roasted")
  - Output: 384-dimensional float vector
  - These vectors capture semantic meaning — similar foods have similar vectors
  - Used for both seeding (this script) and querying (Go server at inference time)

Why 384 dimensions?
  - all-MiniLM-L6-v2 is small (22M params) and fast
  - 384 dims is enough for food name similarity
  - Larger models (768-dim, 1024-dim) would be overkill for matching
    "grilled chicken breast" to "Chicken, broilers, breast, roasted"

Usage:
  pip install -r requirements.txt
  python seed_pgvector.py

Environment variables:
  PG_HOST     (default: localhost)
  PG_PORT     (default: 5432)
  PG_DB       (default: fitos)
  PG_USER     (default: fitos)
  PG_PASSWORD (default: fitos_dev)
"""

import json
import os
import sys
import zipfile
from io import BytesIO
from pathlib import Path

import psycopg2
import requests
from sentence_transformers import SentenceTransformer

# ─── Configuration ──────────────────────────────────────────────────────────

PG_HOST = os.getenv("PG_HOST", "localhost")
PG_PORT = os.getenv("PG_PORT", "5432")
PG_DB = os.getenv("PG_DB", "fitos")
PG_USER = os.getenv("PG_USER", "fitos")
PG_PASSWORD = os.getenv("PG_PASSWORD", "fitos_dev")

# USDA FoodData Central API - Foundation Foods dataset
# This contains ~2,500 well-characterized reference foods with complete nutrient data
USDA_FOUNDATION_URL = "https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_foundation_food_json_2024-10-31.zip"

# Local cache path (avoid re-downloading on retry)
CACHE_DIR = Path(__file__).parent.parent / "seed"
CACHE_ZIP = CACHE_DIR / "foundation_foods.zip"
CACHE_JSON = CACHE_DIR / "foundation_foods.json"

# Nutrient IDs we care about (from USDA's nutrient numbering system)
NUTRIENT_MAP = {
    1008: "calories",     # Energy (kcal)
    1003: "protein",      # Protein (g)
    1005: "carbs",        # Carbohydrate, by difference (g)
    1004: "fat",          # Total lipid (fat) (g)
    1079: "fiber",        # Fiber, total dietary (g)
    2000: "sugar",        # Sugars, total including NLEA (g)
}


def download_usda_data():
    """Download and extract USDA Foundation Foods JSON."""
    if CACHE_JSON.exists():
        print(f"Using cached data: {CACHE_JSON}")
        with open(CACHE_JSON) as f:
            return json.load(f)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if not CACHE_ZIP.exists():
        print(f"Downloading USDA Foundation Foods from:\n  {USDA_FOUNDATION_URL}")
        resp = requests.get(USDA_FOUNDATION_URL, stream=True, timeout=120)
        resp.raise_for_status()

        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        with open(CACHE_ZIP, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded * 100 // total
                    print(f"\r  Downloaded: {downloaded // (1024*1024)}MB / {total // (1024*1024)}MB ({pct}%)", end="")
        print()

    print("Extracting ZIP...")
    with zipfile.ZipFile(CACHE_ZIP) as zf:
        # Find the JSON file inside the zip
        json_files = [n for n in zf.namelist() if n.endswith(".json")]
        if not json_files:
            raise RuntimeError("No JSON file found in USDA ZIP")

        json_name = json_files[0]
        print(f"  Extracting: {json_name}")
        with zf.open(json_name) as jf:
            data = json.load(jf)

        # Cache the extracted JSON for next time
        with open(CACHE_JSON, "w") as f:
            json.dump(data, f)

    return data


def extract_nutrients(food):
    """Extract macros from a USDA food item's nutrient list."""
    nutrients = {
        "calories": 0.0,
        "protein": 0.0,
        "carbs": 0.0,
        "fat": 0.0,
        "fiber": 0.0,
        "sugar": 0.0,
    }

    for fn in food.get("foodNutrients", []):
        nutrient = fn.get("nutrient", {})
        nid = nutrient.get("id")
        if nid in NUTRIENT_MAP:
            # Amount is per 100g (USDA standard)
            amount = fn.get("amount", 0.0)
            if amount is None:
                amount = 0.0
            nutrients[NUTRIENT_MAP[nid]] = float(amount)

    return nutrients


def parse_foods(data):
    """Parse USDA JSON into a list of food dicts with macros."""
    foods = []

    # Handle both formats: {"FoundationFoods": [...]} or [...]
    if isinstance(data, dict):
        items = data.get("FoundationFoods", data.get("foods", []))
    else:
        items = data

    for food in items:
        fdc_id = food.get("fdcId")
        description = food.get("description", "").strip()
        category = food.get("foodCategory", {})
        if isinstance(category, dict):
            category = category.get("description", "")

        if not fdc_id or not description:
            continue

        nutrients = extract_nutrients(food)

        # Skip foods with zero calories (water, spices with negligible calories, etc.)
        # These aren't useful for meal macro estimation
        if nutrients["calories"] < 1:
            continue

        foods.append({
            "fdc_id": fdc_id,
            "description": description,
            "category": category or None,
            **nutrients,
        })

    return foods


def embed_foods(foods, model):
    """Embed food descriptions using sentence-transformers."""
    descriptions = [f["description"] for f in foods]
    print(f"Embedding {len(descriptions)} food descriptions...")

    # Batch encoding is much faster than one-at-a-time
    # show_progress_bar requires tqdm (installed with sentence-transformers)
    embeddings = model.encode(descriptions, show_progress_bar=True, batch_size=64)

    for food, emb in zip(foods, embeddings):
        food["embedding"] = emb.tolist()

    return foods


def insert_foods(foods, conn):
    """Insert foods into pgvector database."""
    print(f"Inserting {len(foods)} foods into database...")

    cur = conn.cursor()

    # Clear existing data (idempotent re-run)
    cur.execute("TRUNCATE TABLE usda_foods RESTART IDENTITY")

    # Batch insert using executemany
    insert_sql = """
        INSERT INTO usda_foods
            (fdc_id, description, category,
             calories_per_100g, protein_per_100g, carb_per_100g, fat_per_100g,
             fiber_per_100g, sugar_per_100g, embedding)
        VALUES
            (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
    """

    batch = []
    for food in foods:
        # pgvector expects the vector as a string like "[0.1, 0.2, ...]"
        emb_str = "[" + ",".join(str(x) for x in food["embedding"]) + "]"
        batch.append((
            food["fdc_id"],
            food["description"],
            food["category"],
            food["calories"],
            food["protein"],
            food["carbs"],
            food["fat"],
            food["fiber"],
            food["sugar"],
            emb_str,
        ))

    # Insert in chunks to show progress
    chunk_size = 100
    for i in range(0, len(batch), chunk_size):
        chunk = batch[i:i + chunk_size]
        cur.executemany(insert_sql, chunk)
        print(f"  Inserted {min(i + chunk_size, len(batch))}/{len(batch)} rows")

    # Create IVFFlat index AFTER data insertion
    # IVFFlat needs existing data to build clusters — creating on empty table is useless
    print("Creating IVFFlat index...")
    cur.execute("DROP INDEX IF EXISTS usda_foods_embedding_idx")
    cur.execute("""
        CREATE INDEX usda_foods_embedding_idx
        ON usda_foods USING ivfflat (embedding vector_cosine_ops)
        WITH (lists = 100)
    """)

    conn.commit()
    cur.close()
    print("Done!")


def main():
    # Step 1: Download USDA data
    print("=" * 60)
    print("FitOS RAG Seeder — USDA FoodData Central → pgvector")
    print("=" * 60)

    data = download_usda_data()

    # Step 2: Parse foods and extract macros
    foods = parse_foods(data)
    print(f"Parsed {len(foods)} foods with macros")

    if not foods:
        print("ERROR: No foods parsed. Check the USDA data format.")
        sys.exit(1)

    # Step 3: Load embedding model and embed food descriptions
    print("Loading embedding model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    foods = embed_foods(foods, model)

    # Step 4: Connect to PostgreSQL and insert
    print(f"Connecting to PostgreSQL at {PG_HOST}:{PG_PORT}/{PG_DB}...")
    conn = psycopg2.connect(
        host=PG_HOST,
        port=PG_PORT,
        dbname=PG_DB,
        user=PG_USER,
        password=PG_PASSWORD,
    )
    try:
        insert_foods(foods, conn)

        # Verify
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM usda_foods")
        count = cur.fetchone()[0]
        print(f"\nVerification: {count} rows in usda_foods")

        # Sample query to verify embeddings work
        cur.execute("""
            SELECT description, calories_per_100g, protein_per_100g
            FROM usda_foods
            ORDER BY embedding <=> (
                SELECT embedding FROM usda_foods WHERE description ILIKE '%%chicken%%' LIMIT 1
            )
            LIMIT 5
        """)
        print("\nSample similarity search for 'chicken':")
        for row in cur.fetchall():
            print(f"  {row[0]}: {row[1]} cal, {row[2]}g protein per 100g")
        cur.close()
    finally:
        conn.close()


if __name__ == "__main__":
    main()
