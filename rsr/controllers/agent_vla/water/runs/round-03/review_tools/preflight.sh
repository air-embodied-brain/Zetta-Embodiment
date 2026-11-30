#!/usr/bin/env bash
set -euo pipefail
run=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
root=$(cd "$run/../.." && pwd)
exec /usr/bin/python3 "$root/enter.py" /bin/bash -c 'cd "$1"; export PYTHONPATH="$PWD/runtime"; configured=(/home/user/miniconda3/envs/zetta-isaacsim/lib/python3.11/site-packages/isaacsim/extscache/omni.usd.libs-*); export PYTHONPATH="$PYTHONPATH:${configured[0]}"; export LD_LIBRARY_PATH="${configured[0]}/bin:${configured[0]}:/home/user/miniconda3/envs/zetta-isaacsim/lib"; /home/user/miniconda3/envs/zetta-isaacsim/bin/python prepare.py && /usr/bin/python3 validate.py' bash "$run"
