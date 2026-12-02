#!/bin/sh
# Serve the Meridian web app (web/dist) with the live agent API on http://127.0.0.1:8710.
# Falls back to the single-page legacy console when the web app has not been built.
# Set ROUND2_LEGACY_CONSOLE=1 to force the legacy console.
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
if [ -f "$root/web/dist/index.html" ] && [ "${ROUND2_LEGACY_CONSOLE:-0}" != "1" ]; then
  exec uv run --locked --project "$root" --cache-dir "$root/.uv-cache" python "$root/scripts/serve_web.py" "$@"
fi
exec uv run --locked --project "$root" --cache-dir "$root/.uv-cache" round2 serve "$@"
