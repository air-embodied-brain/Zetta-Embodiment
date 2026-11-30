#!/usr/bin/env bash
set -euo pipefail
e=/home/user/miniconda3/envs/zetta-isaacsim
u=$(find "$e/lib/python3.11/site-packages/isaacsim/extscache" -maxdepth 1 -name 'omni.usd.libs-*' | head -1)
export PYTHONPATH="$PWD:$u"
export LD_LIBRARY_PATH="$u/bin:$e/lib"
exec "$e/bin/python" "$@"
