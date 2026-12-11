#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
project_root="$PWD"
tools="$project_root/.local/tools"
run="$project_root/.local/run"
cache="$project_root/.local/cache"
mkdir -p "$tools" "$run" "$cache/ollama" "$run/qdrant" "$run/redis"

fetch() {
  curl -fsSL --retry 2 --max-time 300 "$1" -o "$2"
}

serve() {
  local name="$1"
  shift
  if [[ -f "$run/$name.pid" ]] && kill -0 "$(cat "$run/$name.pid")" 2>/dev/null; then
    return
  fi
  nohup "$@" > "$run/$name.log" 2>&1 < /dev/null &
  echo "$!" > "$run/$name.pid"
}

case "${1:-}" in
  install)
    if [[ "$(uname -sm)" != "Darwin arm64" ]]; then
      echo "This script supports Apple Silicon macOS." >&2
      exit 1
    fi
    command -v initdb >/dev/null
    command -v make >/dev/null
    if [[ ! -x "$tools/qdrant-1.20.3/qdrant" ]]; then
      mkdir -p "$tools/qdrant-1.20.3"
      fetch https://github.com/qdrant/qdrant/releases/download/v1.20.3/qdrant-aarch64-apple-darwin.tar.gz "$tools/qdrant.tgz"
      tar -xf "$tools/qdrant.tgz" -C "$tools/qdrant-1.20.3"
    fi
    if [[ ! -x "$tools/ollama-0.40.21/ollama" ]]; then
      mkdir -p "$tools/ollama-0.40.21"
      fetch https://github.com/ollama/ollama/releases/download/v0.40.21/ollama-darwin.tgz "$tools/ollama.tgz"
      tar -xf "$tools/ollama.tgz" -C "$tools/ollama-0.40.21"
    fi
    if [[ ! -x "$tools/redis-8.2.13/src/redis-server" ]]; then
      fetch https://download.redis.io/releases/redis-8.2.13.tar.gz "$tools/redis.tar.gz"
      tar -xf "$tools/redis.tar.gz" -C "$tools"
      make -C "$tools/redis-8.2.13" -j 4 BUILD_TLS=no redis-server redis-cli
    fi
    ;;
  start)
    if [[ ! -f .env ]]; then
      python3 scripts/create_env.py --native-macos
    fi
    if [[ ! -f "$run/postgres/PG_VERSION" ]]; then
      pg_password="$(sed -n 's/^POSTGRES_PASSWORD=//p' .env)"
      if [[ ! "$pg_password" =~ ^[A-Za-z0-9_-]{20,}$ ]]; then
        echo "Create a native .env with scripts/create_env.py --native-macos." >&2
        exit 1
      fi
      initdb -D "$run/postgres" -U campus --auth-local=trust --auth-host=scram-sha-256 --encoding=UTF8
      pg_ctl -D "$run/postgres" -l "$run/postgres.log" -o "-h 127.0.0.1 -p 55439 -k $run" start
      # Feed the ephemeral project credential via stdin instead of a command-line argument.
      printf "ALTER USER campus PASSWORD '%s';\nCREATE DATABASE campus;\nCREATE DATABASE campus_test;\n" "$pg_password" |
        psql -X -w -v ON_ERROR_STOP=1 -h "$run" -p 55439 -U campus postgres >/dev/null
    elif ! pg_ctl -D "$run/postgres" status >/dev/null; then
      pg_ctl -D "$run/postgres" -l "$run/postgres.log" -o "-h 127.0.0.1 -p 55439 -k $run" start
    fi
    cd "$run"
    serve qdrant env QDRANT__SERVICE__HOST=127.0.0.1 QDRANT__SERVICE__HTTP_PORT=56333 \
      QDRANT__SERVICE__GRPC_PORT=56334 QDRANT__STORAGE__STORAGE_PATH="$run/qdrant" \
      QDRANT__STORAGE__SNAPSHOTS_PATH="$run/qdrant/snapshots" QDRANT__TELEMETRY_DISABLED=true "$tools/qdrant-1.20.3/qdrant"
    serve redis "$tools/redis-8.2.13/src/redis-server" --bind 127.0.0.1 --port 56379 --dir "$run/redis" \
      --appendonly yes --maxmemory 256mb --maxmemory-policy noeviction
    serve ollama env OLLAMA_HOST=127.0.0.1:51434 OLLAMA_MODELS="$cache/ollama" OLLAMA_NO_CLOUD=1 \
      OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1 "$tools/ollama-0.40.21/ollama" serve
    echo "Started isolated services. Logs: $run"
    ;;
  stop)
    for service in ollama redis qdrant; do
      file="$run/$service.pid"
      if [[ -f "$file" ]]; then
        pid="$(cat "$file")"
        if ps -p "$pid" -o command= | grep -F "$tools/" | grep -q "$service"; then
          kill "$pid" || true
        fi
        rm -f "$file"
      fi
    done
    if pg_ctl -D "$run/postgres" status >/dev/null 2>&1; then
      pg_ctl -D "$run/postgres" -m fast stop
    fi
    ;;
  *)
    echo "Usage: bash scripts/native-macos.sh {install|start|stop}" >&2
    exit 2
    ;;
esac
