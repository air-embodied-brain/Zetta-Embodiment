#!/usr/bin/env bash
set -euo pipefail

# Prepare a fresh privileged ARX campaign and stop after clustering.
# The source campaign is intentionally never modified.
#
# Usage:
#   fork_arx_campaign_to_cluster.sh \
#     --scenes-root runs/arx_pickup_test_tube_10_new \
#     --calibration runs/arx_gateway_trace_episode000000_attempt1/robot_calibration.json \
#     --output runs/arx_campaign_retry

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${ARX_PYTHON:-$ROOT/../miniconda3/envs/zetta-mujoco/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  if [[ -x "/home/user/miniconda3/envs/zetta-mujoco/bin/python" ]]; then
    PYTHON="/home/user/miniconda3/envs/zetta-mujoco/bin/python"
  else
    PYTHON="$(command -v python)"
  fi
fi

SCENES=""
CALIBRATION=""
OUTPUT=""
WORKERS="$(hostname)"
CONCURRENCY="4"
VLA_PORT="5581"
GATEWAY_PORT="5682"
MODEL="gpt-5.6-terra"
START_ZEVA="${ARX_START_ZEVA:-1}"
VLA_GPUS="${ARX_VLA_GPUS:-}"

usage() {
  sed -n '1,14p' "$0"
  echo ""
  echo "Options: --scenes-root PATH --calibration PATH --output PATH"
  echo "         [--workers HOSTS] [--concurrency N] [--vla-port N]"
  echo "         [--gateway-port N] [--model MODEL]"
  echo "Environment: ARX_START_ZEVA=0 disables local Zeva startup;"
  echo "            ARX_VLA_GPUS=0,1,... overrides dynamic GPU selection."
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --scenes-root) SCENES="$2"; shift 2 ;;
    --calibration) CALIBRATION="$2"; shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --concurrency) CONCURRENCY="$2"; shift 2 ;;
    --vla-port) VLA_PORT="$2"; shift 2 ;;
    --gateway-port) GATEWAY_PORT="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -n "$SCENES" && -n "$CALIBRATION" && -n "$OUTPUT" ]] || {
  echo "--scenes-root, --calibration, and --output are required" >&2
  usage >&2
  exit 2
}

SCENES="$(realpath "$SCENES")"
CALIBRATION="$(realpath "$CALIBRATION")"
OUTPUT="$(realpath -m "$OUTPUT")"
[[ -d "$SCENES" ]] || { echo "missing scenes root: $SCENES" >&2; exit 2; }
[[ -f "$CALIBRATION" ]] || { echo "missing calibration: $CALIBRATION" >&2; exit 2; }
[[ ! -e "$OUTPUT" ]] || { echo "output already exists: $OUTPUT" >&2; exit 2; }

[[ "$CONCURRENCY" =~ ^[1-9][0-9]*$ ]] || { echo "invalid concurrency: $CONCURRENCY" >&2; exit 2; }
[[ "$VLA_PORT" =~ ^[0-9]+$ && "$GATEWAY_PORT" =~ ^[0-9]+$ ]] || {
  echo "VLA and gateway ports must be numeric" >&2; exit 2
}
if (( GATEWAY_PORT <= VLA_PORT + CONCURRENCY )); then
  echo "gateway port range overlaps VLA pool; choose a disjoint --gateway-port" >&2
  exit 2
fi

select_gpus() {
  local count="$1"
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    seq 0 $((count - 1))
    return
  fi
  mapfile -t rows < <(
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu \
      --format=csv,noheader,nounits |
      awk -F', *' '{print $1 ":" $2 ":" $3}' |
      sort -t: -k2,2n -k3,3n
  )
  ((${#rows[@]} >= count)) || {
    echo "need $count GPUs, found ${#rows[@]}" >&2
    return 2
  }
  for row in "${rows[@]:0:count}"; do echo "${row%%:*}"; done
}

if [[ -n "$VLA_GPUS" ]]; then
  [[ "$VLA_GPUS" =~ ^[0-9]+(,[0-9]+)*$ ]] || {
    echo "ARX_VLA_GPUS must be comma-separated GPU ids" >&2; exit 2
  }
  IFS=',' read -r -a SERVER_GPUS <<< "$VLA_GPUS"
  ((${#SERVER_GPUS[@]} == CONCURRENCY)) || {
    echo "ARX_VLA_GPUS must contain exactly $CONCURRENCY GPUs" >&2; exit 2
  }
else
  mapfile -t SERVER_GPUS < <(select_gpus "$CONCURRENCY")
fi

PIDS=()
cleanup() {
  for pid in "${PIDS[@]:-}"; do kill "$pid" 2>/dev/null || true; done
  for pid in "${PIDS[@]:-}"; do wait "$pid" 2>/dev/null || true; done
  if [[ -n "${WORKER_PID:-}" ]] && kill -0 "$WORKER_PID" 2>/dev/null; then
    kill "$WORKER_PID" 2>/dev/null || true
    wait "$WORKER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if [[ "$START_ZEVA" == 1 ]]; then
  for ((i=0; i<CONCURRENCY; i++)); do
    port=$((VLA_PORT + i))
    log="$ROOT/zeva-arx-$port.log"
    env CUDA_VISIBLE_DEVICES="${SERVER_GPUS[$i]}" HOST=127.0.0.1 PORT="$port" \
      ZEVA_OUTPUT_DIR="$ROOT/zeva-arx-$port" \
      "$ROOT/scripts/deployment/start_zeva_arx_task7_server.sh" >"$log" 2>&1 &
    PIDS+=("$!")
    echo "started Zeva PID=${PIDS[-1]} endpoint=127.0.0.1:$port gpu=${SERVER_GPUS[$i]}"
  done
  for ((i=0; i<CONCURRENCY; i++)); do
    port=$((VLA_PORT + i)); log="$ROOT/zeva-arx-$port.log"; deadline=$((SECONDS + 300))
    while (( SECONDS < deadline )); do
      grep -q "Server is ready and listening on tcp://127.0.0.1:$port" "$log" 2>/dev/null && break
      kill -0 "${PIDS[$i]}" 2>/dev/null || { echo "Zeva failed on port $port; see $log" >&2; exit 1; }
      sleep 2
    done
    grep -q "Server is ready and listening on tcp://127.0.0.1:$port" "$log" 2>/dev/null || {
      echo "timed out waiting for Zeva port $port; see $log" >&2; exit 1
    }
  done
fi

"$PYTHON" "$ROOT/scripts/evolution/prepare_arx_campaign.py" \
  --scenes-root "$SCENES" \
  --output "$OUTPUT" \
  --privileged \
  --calibration "$CALIBRATION" \
  --gateway-port "$GATEWAY_PORT" \
  --vla-server-count "$CONCURRENCY"

"$PYTHON" -m zetta.evolution.cli worker \
  --queue-root "$OUTPUT/queue" \
  --host "$WORKERS" \
  --poll-s 2 \
  --concurrency "$CONCURRENCY" &
WORKER_PID=$!

while [[ ! -f "$OUTPUT/state/state.json" ]] || [[ "$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["phase"])' "$OUTPUT/state/state.json")" != "cluster" ]]; do
  "$PYTHON" "$ROOT/scripts/evolution/run_campaign.py" \
    --manifest "$OUTPUT/manifest.json" \
    --root "$OUTPUT/state" \
    --queue-root "$OUTPUT/queue" \
    --tool-catalog "$OUTPUT/tool-catalog.json" \
    --workers "$WORKERS" \
    --model "$MODEL" \
    --once
done

echo "Cluster-ready campaign: $OUTPUT"
echo "Worker stopped; edit the diagnosis prompt/implementation before continuing."
