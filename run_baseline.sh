#!/bin/sh
# Usage: ./run_baseline.sh <rag|graphrag> <questions.jsonl> <answers.jsonl>
set -eu
if [ "$#" -lt 1 ]; then
    echo "usage: $0 <rag|graphrag> <questions.jsonl> <answers.jsonl>" >&2
    exit 2
fi
root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
pipeline=$1
shift
exec uv run --locked --project "$root" --cache-dir "$root/.uv-cache" round2 baseline --pipeline "$pipeline" "$@"
