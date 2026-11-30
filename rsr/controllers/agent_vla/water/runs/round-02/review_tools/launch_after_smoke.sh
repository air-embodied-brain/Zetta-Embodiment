#!/usr/bin/env bash
set -euo pipefail
run=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
root=$(cd "$run/../.." && pwd)
cd "$run"
for pid_file in preflight.pid smoke-right.pid smoke-left.pid; do
    pid=$(cat "$pid_file")
    while kill -0 "$pid" 2>/dev/null && [[ $(ps -o stat= -p "$pid") != Z* ]]; do
        sleep 5
    done
done
test "$(find layouts -name reset.json | wc -l)" -eq 10
python3 audit.py --smoke > smoke/latest_audit.json
test -s smoke/validation.json
python3 review_tools/rtc_parity.py --smoke
python3 review_tools/smoke_timing.py
/usr/bin/python3 "$root/enter.py" /usr/bin/python3 "$run/batch.py" freeze
exec /usr/bin/python3 "$root/enter.py" /usr/bin/python3 "$run/batch.py" launch
