#!/bin/sh
set -eu

# Nibrun hands the HTTP port to the guest as NIBRUN_HTTP_PORT and PORT; the
# OCI contract does not import ENV defaults, so the launcher supplies sane
# defaults and binds all interfaces on the port the guest assigned.
APP_PORT="${NIBRUN_HTTP_PORT:-${PORT:-${WEBGATE_PORT:-8080}}}"
DATA_DIR="${POLYROB_DATA_DIR:-/app/data}"

export HOME="${HOME:-$DATA_DIR}"
export POLYROB_DATA_DIR="$DATA_DIR"
export POLYROB_HOME="${POLYROB_HOME:-$DATA_DIR/.polyrob}"
export WEBVIEW_INSTALL_PREFIX="${WEBVIEW_INSTALL_PREFIX:-$DATA_DIR}"
export WEBGATE_HOST="${WEBGATE_HOST:-0.0.0.0}"
export WEBGATE_PORT="${WEBGATE_PORT:-$APP_PORT}"
export TMPDIR="${TMPDIR:-/tmp}"
export PATH="/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin${PATH:+:$PATH}"
export PYTHONPATH="/app${PYTHONPATH:+:$PYTHONPATH}"
# Nibrun terminates HTTPS at its edge and is the only ingress to the guest, so
# trust its X-Forwarded-Proto/Host headers for scheme-correct CSRF origins.
export FORWARDED_ALLOW_IPS="${FORWARDED_ALLOW_IPS:-*}"

# Nibrun's guest has 256 MiB of RAM. Keep glibc's per-thread arenas small and
# avoid writing bytecode into the image layer.
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export PYTHONDONTWRITEBYTECODE="${PYTHONDONTWRITEBYTECODE:-1}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

# Non-secret defaults for the single-process, multi-tenant deployment.
export POLYROB_POSTURE="${POLYROB_POSTURE:-multitenant}"
export SESSION_REGISTRY_BACKEND="${SESSION_REGISTRY_BACKEND:-sqlite}"
export OPENAI_COMPAT_API_ENABLED="${OPENAI_COMPAT_API_ENABLED:-true}"
export DEFAULT_PROVIDER="${DEFAULT_PROVIDER:-kilo-free}"
export DEFAULT_MODEL="${DEFAULT_MODEL:-openrouter/free}"
export MEMORY_BACKEND="${MEMORY_BACKEND:-sqlite}"

mkdir -p "$DATA_DIR" "$POLYROB_HOME" "$WEBVIEW_INSTALL_PREFIX/logs" "$TMPDIR" 2>/dev/null || true

exec /usr/local/bin/python3 -m webview.server_launcher "$@"
