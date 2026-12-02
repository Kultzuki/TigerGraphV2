#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "[check] Verifying uv.lock against pyproject.toml..."
uv lock --check --offline --cache-dir .uv-cache

echo "[check] Running full offline unittest suite (including boundary, schema-integrity, and submission-checker audits)..."
uv run --locked --cache-dir .uv-cache python -m unittest discover -s tests -v
