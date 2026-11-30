#!/usr/bin/env bash
# Source from any directory; keep Isaac and JAX policy interpreters separate.
ZETTA_BUNDLE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export ZETTA_BUNDLE_ROOT
export PYTHONPATH="$ZETTA_BUNDLE_ROOT/code/Agentic-Embodied:$ZETTA_BUNDLE_ROOT/code/rax${PYTHONPATH:+:$PYTHONPATH}"
export PI05_OPENPI_SOURCE="$ZETTA_BUNDLE_ROOT/code/openpi"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
