#!/usr/bin/env bash
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${PI05_ARX_BUNDLE:?Set checkpoint directory}"
BUNDLE="$PI05_ARX_BUNDLE"
OPENPI="${PI05_OPENPI_SOURCE:-$BUNDLE/code/openpi}"
PYTHON="${PI05_ARX_PYTHON:-$REPO/.pi05-venv/bin/python}"
TOKENIZER="${PI05_TOKENIZER:-$HOME/.cache/openpi/big_vision/paligemma_tokenizer.model}"
for path in "$BUNDLE/params/_METADATA" "$BUNDLE/assets/lift/norm_stats.json" "$OPENPI/src/openpi/models/pi0.py" "$TOKENIZER"; do
  [[ -f "$path" ]] || { echo "missing Pi0.5 artifact: $path" >&2; exit 2; }
done
[[ -x "$PYTHON" ]] || { echo "missing Pi0.5 Python environment: $PYTHON" >&2; exit 2; }
export PYTHONPATH="$REPO:$OPENPI/src:$OPENPI/packages/openpi-client/src"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
exec "$PYTHON" -m robots.arx.pi05.server --checkpoint "$BUNDLE" --tokenizer "$TOKENIZER" \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-5582}" "$@"
