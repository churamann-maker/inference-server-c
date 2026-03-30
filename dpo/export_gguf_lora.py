#!/usr/bin/env python3
"""
export_gguf_lora.py — Convert a HuggingFace LoRA adapter to GGUF format.

llama.cpp requires LoRA adapters in GGUF format. This script converts
the adapter produced by train_lora.py into a .gguf file that can be
loaded by fitos_engine_reload_lora().

Usage:
  python export_gguf_lora.py [--input dpo/output/lora_adapter] [--output models/adapters/nutrition-v1.gguf]

Prerequisites:
  The llama.cpp convert script must be available:
    engine/third_party/llama.cpp/convert_lora_to_gguf.py
"""

import argparse
import os
import subprocess
import sys

LLAMA_CPP_DIR = os.path.join(os.path.dirname(__file__), "..", "engine", "third_party", "llama.cpp")
CONVERT_SCRIPT = os.path.join(LLAMA_CPP_DIR, "convert_lora_to_gguf.py")

DEFAULT_INPUT = os.path.join(os.path.dirname(__file__), "output", "lora_adapter")
DEFAULT_OUTPUT = os.path.join(os.path.dirname(__file__), "..", "models", "adapters", "nutrition-v1.gguf")


def main():
    parser = argparse.ArgumentParser(description="Convert LoRA adapter to GGUF")
    parser.add_argument("--input", default=DEFAULT_INPUT,
                        help="Path to HuggingFace LoRA adapter directory")
    parser.add_argument("--output", default=DEFAULT_OUTPUT,
                        help="Output GGUF file path")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"ERROR: Input directory not found: {args.input}")
        print("  Run 'python train_lora.py --train' first.")
        sys.exit(1)

    if not os.path.exists(CONVERT_SCRIPT):
        print(f"ERROR: llama.cpp convert script not found: {CONVERT_SCRIPT}")
        print("  Make sure the llama.cpp submodule is initialized.")
        sys.exit(1)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    print(f"Converting LoRA adapter to GGUF...")
    print(f"  Input:  {args.input}")
    print(f"  Output: {args.output}")

    cmd = [
        sys.executable, CONVERT_SCRIPT,
        "--outfile", args.output,
        args.input,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"ERROR: Conversion failed:")
        print(result.stderr)
        sys.exit(1)

    print(f"GGUF adapter saved to: {args.output}")
    print(f"  Size: {os.path.getsize(args.output) / (1024*1024):.1f} MB")
    print(f"\nTo reload on the running server:")
    print(f'  curl -X POST -H "Content-Type: application/json" \\')
    print(f'    -d \'{{"loraPath": "{args.output}"}}\' \\')
    print(f'    localhost:8080/api/v1/reload-lora')


if __name__ == "__main__":
    main()
