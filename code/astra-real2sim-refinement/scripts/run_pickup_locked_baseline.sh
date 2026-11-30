#!/usr/bin/env bash
set -euo pipefail
cd /home/user/gkj/astra_modeling_agent
export MUJOCO_GL=egl
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
py=/home/user/chenfu/.venv_data_collect_py312/bin/python
"$py" scripts/pickup_locked_observations.py annotate --force
# Reset placements were audited before this final frozen-observation run.
"$py" scripts/pickup_locked_refinement.py protocol
"$py" scripts/pickup_locked_refinement.py evaluate --workers 6
"$py" scripts/pickup_locked_refinement.py evaluate --workers 6 --stride 15 --out runs/pickup_locked_refinement/baseline_probe
"$py" scripts/pickup_locked_search.py --workers 6
