#!/usr/bin/env bash
set -euo pipefail
slot=$1
uuid=$(nvidia-smi -i "$slot" --query-gpu=uuid --format=csv,noheader)
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits |
awk -F, -v u="$uuid" '$1==u {print $2,$3}' |
while read -r pid memory; do
  test "$(readlink /proc/"$pid"/cwd)" = "$PWD/runtime"
  test "$memory" -lt 350
  printf '%s %s MiB owned discovery context\n' "$pid" "$memory"
done >"smoke-gpu$slot-check.txt"
