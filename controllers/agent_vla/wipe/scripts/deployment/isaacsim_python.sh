#!/usr/bin/env bash
set -euo pipefail
ISAAC_PYTHON="${ARX_ISAAC_PYTHON:-}"
if [[ -z "$ISAAC_PYTHON" || ! -x "$ISAAC_PYTHON" ]]; then
  echo "ARX_ISAAC_PYTHON must point to Isaac Sim's supported Python launcher" >&2
  exit 2
fi
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-Y}"
exec "$ISAAC_PYTHON" "$@"
