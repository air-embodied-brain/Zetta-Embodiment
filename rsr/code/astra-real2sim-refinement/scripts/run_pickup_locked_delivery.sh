#!/usr/bin/env bash
set -euo pipefail
cd /home/user/gkj/astra_modeling_agent
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=/home/user/chenfu/.venv_data_collect_py312/bin/python
while pgrep -f '[p]ython scripts/pickup_locked_search.py --workers 6' >/dev/null; do
  sleep 10
done
test -f runs/pickup_locked_refinement/accepted.json
"$py" scripts/pickup_locked_search.py --finalize --workers 6
"$py" scripts/export_pickup_locked_bundle.py all --workers 6
