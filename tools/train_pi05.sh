#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
openpi="$root/code/openpi"
training="$root/training/pi05"
environment="${PI05_TRAIN_ENV:-$training/.venv}"
python="${PI05_TRAIN_PYTHON:-$environment/bin/python}"

case "${1:-help}" in
  setup)
    requirements="$(mktemp)"
    trap 'rm -f "$requirements"' EXIT
    uv export --project "$openpi" --frozen --no-dev --no-emit-project --no-emit-workspace \
      --no-hashes --no-header --format requirements-txt --output-file "$requirements" >/dev/null
    uv venv --python 3.11 "$environment"
    uv pip install --python "$environment/bin/python" -r "$requirements"
    ;;
  prepare|train|bind-checkpoint)
    operation="$1"
    shift
    if [[ ! -x "$python" ]]; then
      echo "Run bash tools/train_pi05.sh setup or set PI05_TRAIN_PYTHON." >&2
      exit 2
    fi
    export PYTHONPATH="$root/code/Agentic-Embodied:$openpi/src:$openpi/packages/openpi-client/src:$openpi/scripts${PYTHONPATH:+:$PYTHONPATH}"
    if [[ "$operation" == prepare ]]; then
      exec "$python" "$training/prepare.py" "$@"
    fi
    if [[ "$operation" == bind-checkpoint ]]; then
      exec "$python" "$training/bind_checkpoint.py" "$@"
    fi
    exec "$python" -u "$training/trainer.py" "$@"
    ;;
  help|-h|--help)
    printf '%s\n' "Usage: bash tools/train_pi05.sh {setup|prepare|train|bind-checkpoint} [args]" \
      "See training/pi05/README.md for the data contract and example."
    ;;
  *)
    echo "Unknown operation: $1" >&2
    exit 2
    ;;
esac
