#!/usr/bin/env bash
set -euo pipefail
run=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$run"
batch=$(cat batch.pid)
while kill -0 "$batch" 2>/dev/null && [[ $(ps -o stat= -p "$batch") != Z* ]]; do
    sleep 10
done
test "$(find rollouts -name render_status.json | wc -l)" -eq 20
python3 round_extract.py --verify
python3 review_tools/paired_tables.py
python3 review_tools/outcomes.py
python3 review_tools/pour_preflow.py
python3 review_tools/rtc_parity.py
/home/user/miniconda3/envs/zetta-isaacsim/bin/python review_tools/paired_start.py
/home/user/miniconda3/envs/zetta-isaacsim/bin/python review_tools/sheets.py
python3 - <<'PY'
from batch import RUN, read, sha
r=read(RUN/"manifest.json")
for path,expected in r["frozen_sha256"].items():
    assert sha(RUN/path)==expected, path
print("Manifest dependencies still match their pre-rollout hashes.")
PY
