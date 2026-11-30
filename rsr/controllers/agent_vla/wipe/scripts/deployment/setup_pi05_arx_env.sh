#!/usr/bin/env bash
# Install from the bundled lock without changing the externally owned bundle.
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
BUNDLE="${PI05_ARX_BUNDLE:-/opt/external/pi05-lift-rtc-v2-7000}"
ENV_DIR="${PI05_ENV_DIR:-$REPO/.pi05-venv}"
export TMPDIR="${PI05_TMPDIR:-/tmp}"
REQ="$(mktemp)"
trap 'unlink "$REQ"' EXIT
uv export --project "$BUNDLE/code/openpi" --frozen --no-dev --no-emit-project --no-emit-workspace --no-hashes --no-header --format requirements-txt --output-file "$REQ" > /dev/null
uv venv --python 3.11 "$ENV_DIR"
uv pip install --python "$ENV_DIR/bin/python" -r "$REQ" 'pyzmq>=26,<28' 'msgpack>=1,<2'
echo "Ready: PI05_ARX_PYTHON=$ENV_DIR/bin/python scripts/deployment/start_pi05_arx_server.sh"
