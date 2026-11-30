#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
: "${PI05_ARX_BUNDLE:?Set checkpoint directory}"
: "${PI05_ARX_PYTHON:?Set policy Python interpreter}"
: "${PI05_TOKENIZER:?Set tokenizer file}"
export PI05_OPENPI_SOURCE="${PI05_OPENPI_SOURCE:-$ROOT/code/openpi}"
exec bash "$ROOT/code/Agentic-Embodied/scripts/deployment/start_pi05_arx_server.sh" "$@"
