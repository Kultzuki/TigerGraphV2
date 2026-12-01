#!/bin/sh
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)

read_dotenv() {
  key=$1
  env_file="$root/.env"
  [ -f "$env_file" ] || return 0
  awk -v k="$key" '
    /^[[:space:]]*(#|$)/ { next }
    {
      sub(/^[[:space:]]*export[[:space:]]+/, "")
      idx = index($0, "=")
      if (idx == 0) next
      name = substr($0, 1, idx - 1)
      gsub(/^[[:space:]]+|[[:space:]]+$/, "", name)
      if (name == k) {
        val = substr($0, idx + 1)
        gsub(/^[[:space:]]+|[[:space:]]+$/, "", val)
        if ((substr(val, 1, 1) == "\"" && substr(val, length(val), 1) == "\"") ||
            (substr(val, 1, 1) == "\x27" && substr(val, length(val), 1) == "\x27")) {
          val = substr(val, 2, length(val) - 2)
        }
        last = val
      }
    }
    END { printf "%s", last }
  ' "$env_file"
}

tg_host=${TG_HOST:-$(read_dotenv TG_HOST)}
tg_restpp_port=${TG_RESTPP_PORT:-$(read_dotenv TG_RESTPP_PORT)}
tg_gsql_port=${TG_GSQL_PORT:-$(read_dotenv TG_GSQL_PORT)}

case "$tg_host" in
  http://127.0.0.1*|http://localhost*)
    base=${tg_host%/}
    hostport=${base#http://}
    case "$hostport" in
      *:*)
        echo_url="$base/echo"
        gsql_probe_url="$base/gsql/v1/version"
        ;;
      *)
        restpp_port=${tg_restpp_port:-9000}
        gsql_port=${tg_gsql_port:-14240}
        echo_url="$base:$restpp_port/echo"
        gsql_probe_url="$base:$gsql_port/gsql/v1/version"
        ;;
    esac

    if [ -f "$root/docker-compose.yml" ]; then
      if ! command -v docker >/dev/null 2>&1; then
        for d in "$HOME/.docker/bin" "/Applications/Docker.app/Contents/Resources/bin" "/usr/local/bin" "/opt/homebrew/bin"; do
          if [ -x "$d/docker" ]; then
            PATH="$d:$PATH"
            export PATH
            break
          fi
        done
      fi
      docker compose -f "$root/docker-compose.yml" up -d tigergraph
    fi

    deadline=$(( $(date +%s) + 180 ))
    restpp_ready=0
    while [ "$(date +%s)" -lt "$deadline" ]; do
      if curl -fsS --max-time 2 "$echo_url" >/dev/null 2>&1; then
        restpp_ready=1
        break
      fi
      sleep 2
    done
    if [ "$restpp_ready" -ne 1 ]; then
      echo "Timed out waiting for local TigerGraph RESTPP /echo at $echo_url" >&2
      exit 1
    fi

    gsql_ready=0
    while [ "$(date +%s)" -lt "$deadline" ]; do
      code=$(curl -sS --max-time 2 -o /dev/null -w '%{http_code}' "$gsql_probe_url" 2>/dev/null || printf '000')
      case "$code" in
        000|502|503|504)
          sleep 2
          ;;
        *)
          gsql_ready=1
          break
          ;;
      esac
    done
    if [ "$gsql_ready" -ne 1 ]; then
      echo "Timed out waiting for local TigerGraph GSQL HTTP endpoint at $gsql_probe_url" >&2
      exit 1
    fi
    ;;
esac

exec uv run --locked --project "$root" --cache-dir "$root/.uv-cache" round2 build "$@"
