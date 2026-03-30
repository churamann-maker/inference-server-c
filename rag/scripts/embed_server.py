#!/usr/bin/env python3
"""
embed_server.py — Lightweight HTTP server for text embeddings.

Serves a single endpoint:
  POST /embed  {"text": "grilled chicken breast"}
  → {"embedding": [0.12, -0.45, ...]}  (384 dims)

The Go server calls this at query time to embed food names for
pgvector similarity search. The model is loaded once at startup
and kept in memory.

Why a separate service?
  - sentence-transformers is Python-only (PyTorch)
  - The Go server handles HTTP and inference coordination
  - This service handles text embedding only
  - On the Mac Mini, this will run as a systemd service alongside the Go server

Usage:
  python embed_server.py  # listens on port 8081
"""

import json
import os
from http.server import HTTPServer, BaseHTTPRequestHandler

from sentence_transformers import SentenceTransformer

PORT = int(os.getenv("EMBED_PORT", "8081"))

# Load model once at startup (~1 second, ~80MB RAM)
print(f"Loading embedding model (all-MiniLM-L6-v2)...")
model = SentenceTransformer("all-MiniLM-L6-v2")
print(f"Model loaded. Listening on port {PORT}")


class EmbedHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/embed":
            self.send_error(404)
            return

        content_len = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_len)

        try:
            req = json.loads(body)
            text = req.get("text", "")
            if not text:
                self.send_error(400, "missing 'text' field")
                return

            # Encode single text — ~5ms on CPU
            embedding = model.encode(text).tolist()

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"embedding": embedding}).encode())

        except Exception as e:
            self.send_error(500, str(e))

    def log_message(self, format, *args):
        # Suppress request logging for cleaner output
        pass


if __name__ == "__main__":
    server = HTTPServer(("", PORT), EmbedHandler)
    print(f"Embedding server ready at http://localhost:{PORT}/embed")
    server.serve_forever()
