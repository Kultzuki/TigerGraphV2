#!/bin/sh
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
exec uv run --locked --project "$root" --cache-dir "$root/.uv-cache" round2 serve "$@"
