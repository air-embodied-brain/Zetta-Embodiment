#!/usr/bin/env bash
set -euo pipefail

# Isaac Sim must be installed by its supported launcher/container.  This
# script installs the complete Zetta runtime into the same interpreter, while
# keeping MuJoCo and Kit native libraries out of zetta-mujoco.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${ARX_ISAAC_PYTHON:-${PYTHON:-python}}"
"$PYTHON" -m pip install --upgrade pip setuptools wheel
"$PYTHON" -m pip install -e "$ROOT[test,ray]" pytest pyzmq
"$PYTHON" -m pip check
"$PYTHON" - <<'PY'
import importlib.util
for name in ("numpy", "pydantic", "httpx", "zmq", "msgpack", "zetta", "robots"):
    if importlib.util.find_spec(name) is None: raise SystemExit(f"missing Zetta dependency: {name}")
if importlib.util.find_spec("isaacsim") is None:
    raise SystemExit("Isaac Sim is not installed in this interpreter; use its Python launcher")
print("zetta-isaacsim runtime ready")
PY
