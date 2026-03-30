#!/usr/bin/env python3
"""
train_lora.py — DPO fine-tuning to produce a LoRA adapter.

=== DPO (DIRECT PREFERENCE OPTIMIZATION) ===

DPO trains the model to prefer "accepted" outputs over "rejected" outputs,
without needing a separate reward model. It directly optimizes the language
model policy using preference pairs.

Input: pairs of (accepted, rejected) meal analyses from the dpo_feedback table
Output: a LoRA adapter that, when applied, makes the model produce outputs
        more similar to what users accepted and less similar to what they rejected

=== LoRA (LOW-RANK ADAPTATION) ===

Instead of fine-tuning all model weights (2.7GB for Moondream2), LoRA adds
small "adapter" matrices to specific layers. These adapters are typically
10-50MB — much cheaper to train, store, and hot-swap.

Java analogy: like a decorator pattern. The base model is unchanged; the LoRA
adapter "decorates" it with additional behavior at specific layers.

=== WORKFLOW ===

1. Export feedback pairs from PostgreSQL (dpo_feedback table)
2. Format as DPO training data (prompt, chosen, rejected)
3. Train LoRA adapter using Hugging Face TRL + DPO loss
4. Export adapter to GGUF format (compatible with llama.cpp)
5. Hot-reload via POST /api/v1/reload-lora

Usage:
  python train_lora.py --export-data    # Step 1: export pairs to JSON
  python train_lora.py --train          # Steps 2-3: train LoRA
  python export_gguf_lora.py            # Step 4: convert to GGUF

Prerequisites:
  pip install trl transformers peft datasets psycopg2-binary
"""

import argparse
import json
import os
import sys

# Conditional imports — these are large libraries not needed for data export
try:
    import psycopg2
    HAS_PSYCOPG2 = True
except ImportError:
    HAS_PSYCOPG2 = False


PG_HOST = os.getenv("PG_HOST", "localhost")
PG_PORT = os.getenv("PG_PORT", "5432")
PG_DB = os.getenv("PG_DB", "fitos")
PG_USER = os.getenv("PG_USER", "fitos")
PG_PASSWORD = os.getenv("PG_PASSWORD", "fitos_dev")

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
DATA_FILE = os.path.join(OUTPUT_DIR, "dpo_pairs.json")


def export_data():
    """Export DPO preference pairs from PostgreSQL to JSON."""
    if not HAS_PSYCOPG2:
        print("ERROR: psycopg2 not installed. Run: pip install psycopg2-binary")
        sys.exit(1)

    conn = psycopg2.connect(
        host=PG_HOST, port=PG_PORT, dbname=PG_DB,
        user=PG_USER, password=PG_PASSWORD,
    )
    cur = conn.cursor()
    cur.execute("""
        SELECT accepted_json, rejected_json, user_context
        FROM dpo_feedback
        WHERE rejected_json IS NOT NULL
        ORDER BY created_at
    """)

    pairs = []
    for row in cur.fetchall():
        accepted, rejected, context = row
        pairs.append({
            "chosen": json.dumps(accepted),
            "rejected": json.dumps(rejected),
            "context": context or "",
        })

    cur.close()
    conn.close()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(DATA_FILE, "w") as f:
        json.dump(pairs, f, indent=2)

    print(f"Exported {len(pairs)} DPO pairs to {DATA_FILE}")

    if len(pairs) < 50:
        print(f"WARNING: Only {len(pairs)} pairs. DPO typically needs 50+ pairs for meaningful improvement.")

    return pairs


def train():
    """Train a LoRA adapter using DPO loss."""
    try:
        from datasets import Dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import DPOConfig, DPOTrainer
    except ImportError:
        print("ERROR: Training dependencies not installed.")
        print("  pip install trl transformers peft datasets torch")
        sys.exit(1)

    # Load data
    if not os.path.exists(DATA_FILE):
        print(f"No data file found at {DATA_FILE}. Run with --export-data first.")
        sys.exit(1)

    with open(DATA_FILE) as f:
        pairs = json.load(f)

    if len(pairs) < 10:
        print(f"Only {len(pairs)} pairs — too few for meaningful training.")
        sys.exit(1)

    print(f"Training on {len(pairs)} DPO pairs...")

    # Format for DPO trainer
    # Each example needs: prompt, chosen, rejected
    train_data = []
    for pair in pairs:
        train_data.append({
            "prompt": "Analyze this meal and list the food items with portion sizes.",
            "chosen": pair["chosen"],
            "rejected": pair["rejected"],
        })

    dataset = Dataset.from_list(train_data)

    # Load base model
    model_name = "vikhyatk/moondream2"
    print(f"Loading base model: {model_name}")
    model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # LoRA config — small adapter targeting attention layers
    lora_config = LoraConfig(
        r=16,                   # Rank — lower = smaller adapter, higher = more capacity
        lora_alpha=32,          # Scaling factor
        target_modules=["q_proj", "v_proj"],  # Which layers to adapt
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # DPO training config
    output_dir = os.path.join(OUTPUT_DIR, "lora_adapter")
    training_args = DPOConfig(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=5e-5,
        logging_steps=10,
        save_strategy="epoch",
        remove_unused_columns=False,
    )

    # Train
    trainer = DPOTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    trainer.train()
    trainer.save_model(output_dir)
    print(f"\nLoRA adapter saved to {output_dir}")
    print("Next step: convert to GGUF with export_gguf_lora.py")


def main():
    parser = argparse.ArgumentParser(description="DPO fine-tuning for FitOS meal analysis")
    parser.add_argument("--export-data", action="store_true",
                        help="Export DPO pairs from database to JSON")
    parser.add_argument("--train", action="store_true",
                        help="Train LoRA adapter using DPO")
    args = parser.parse_args()

    if args.export_data:
        export_data()
    elif args.train:
        train()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
