#!/usr/bin/env bash
set -euo pipefail

# Prepare and run a fresh ARX privileged campaign.
#
# Required environment:
#   CODEX_API_KEY       provider credential (never written to campaign files)
# Optional environment:
#   CODEX_BASE_URL      defaults to https://kitcoding.com/v1
#   ARX_SCENES_ROOT     defaults to runs/arx_pickup_test_tube_10_new
#   ARX_CALIBRATION     defaults to the checked-in trace calibration path
#   ARX_PRM_CONFIG     JSON configuration for post-episode PRM scoring; unset disables it
#   ARX_CAMPAIGN_ROOT   explicit output directory; otherwise timestamped
#   ARX_WORKERS         worker host list; defaults to the local hostname
#   ARX_MAX_GENERATIONS defaults to 10
#   ARX_ROLLOUTS defaults to 4 parallel rollout servers/workers
#   ARX_SEEDS_PER_SCENE defaults to 1 training trial per scene per generation
#   ARX_TRAIN_SCENE_IDS comma-separated training subset; heldout uses all scenes
#   ARX_PROMPT_MODE legacy, cause_prevention, or consequence_correction
#   ARX_FALSE_POSITIVE_THRESHOLD defaults to 0.5 (advisory threshold)
#   ARX_START_ZEVA      set to 1 to start the local Zeva server in this process
#   ARX_VLA_GPU         CUDA device list for the local Zeva/VLA server, e.g. 0 or 2
#   ARX_SIM_GPU         CUDA device list for simulation workers, e.g. 1 or 0,1
#   ARX_SIM_GL          MuJoCo backend when ARX_SIM_GPU is set (defaults to egl)
#   ARX_SIM_EGL_DEVICE_ID EGL ordinal inside ARX_SIM_GPU (defaults to 0)
#   ARX_SIM_BACKEND mujoco or isaacsim (defaults to mujoco)
#
# The campaign supervisor and worker stay in the foreground. Stop with Ctrl-C.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${ARX_PYTHON:-$ROOT/../miniconda3/envs/zetta-mujoco/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="$(command -v python)"
fi

SCENES="${ARX_SCENES_ROOT:-$ROOT/runs/arx_pickup_test_tube_10_new}"
CALIBRATION="${ARX_CALIBRATION:-$ROOT/runs/arx_gateway_trace_episode000000_attempt1/robot_calibration.json}"
PRM_CONFIG="${ARX_PRM_CONFIG:-}"
CAMPAIGN="${ARX_CAMPAIGN_ROOT:-$ROOT/runs/arx_campaign_$(date +%Y%m%d_%H%M%S)}"
WORKERS="${ARX_WORKERS:-$(hostname)}"
MAX_GENERATIONS="${ARX_MAX_GENERATIONS:-10}"
ROLLOUTS="${ARX_ROLLOUTS:-4}"
SEEDS_PER_SCENE="${ARX_SEEDS_PER_SCENE:-1}"
PROMPT_MODE="${ARX_PROMPT_MODE:-legacy}"
FALSE_POSITIVE_THRESHOLD="${ARX_FALSE_POSITIVE_THRESHOLD:-0.5}"
VLA_HOST="${ARX_VLA_HOST:-127.0.0.1}"
VLA_PORT="${ARX_VLA_PORT:-5581}"
GATEWAY_PORT="${ARX_GATEWAY_PORT:-5682}"
VLA_GPU="${ARX_VLA_GPU:-}"
SIM_GPU="${ARX_SIM_GPU:-}"
SIM_GL="${ARX_SIM_GL:-egl}"
SIM_EGL_DEVICE_ID="${ARX_SIM_EGL_DEVICE_ID:-0}"
SIM_BACKEND="${ARX_SIM_BACKEND:-mujoco}"

[[ "$SIM_BACKEND" =~ ^(mujoco|isaacsim)$ ]] || { echo "invalid ARX_SIM_BACKEND '$SIM_BACKEND'" >&2; exit 2; }
export ARX_SIM_BACKEND="$SIM_BACKEND"
if [[ "$SIM_BACKEND" == isaacsim ]]; then
  if [[ -z "${ARX_ISAAC_PYTHON:-}" && -x "$ROOT/../miniconda3/envs/real2sim-isaac/bin/python" ]]; then
    export ARX_ISAAC_PYTHON="$ROOT/../miniconda3/envs/real2sim-isaac/bin/python"
  fi
  ISAAC_GATEWAY_LAUNCHER="${ARX_ISAAC_GATEWAY_PYTHON:-$ROOT/scripts/deployment/isaacsim_python.sh}"
  [[ -x "$ISAAC_GATEWAY_LAUNCHER" ]] || { echo "Isaac gateway launcher is not executable: $ISAAC_GATEWAY_LAUNCHER" >&2; exit 2; }
  [[ -x "${ARX_ISAAC_PYTHON:-}" ]] || { echo "ARX_ISAAC_PYTHON must point to Isaac Sim Python" >&2; exit 2; }
  export ARX_ISAAC_GATEWAY_PYTHON="$ISAAC_GATEWAY_LAUNCHER"
fi

[[ "$ROLLOUTS" =~ ^[1-9][0-9]*$ ]] || { echo "invalid ARX_ROLLOUTS '$ROLLOUTS'" >&2; exit 2; }
[[ "$SEEDS_PER_SCENE" =~ ^[1-9][0-9]*$ ]] || { echo "invalid ARX_SEEDS_PER_SCENE '$SEEDS_PER_SCENE'" >&2; exit 2; }
[[ "$ROLLOUTS" == 4 ]] || { echo "ARX_ROLLOUTS must be 4 for privileged campaigns" >&2; exit 2; }
[[ "$PROMPT_MODE" =~ ^(legacy|cause_prevention|consequence_correction)$ ]] || { echo "invalid ARX_PROMPT_MODE" >&2; exit 2; }
[[ "$FALSE_POSITIVE_THRESHOLD" =~ ^0?(\.[0-9]+)?$|^1(\.0*)?$ ]] || { echo "invalid false-positive threshold" >&2; exit 2; }
awk "BEGIN { exit !($FALSE_POSITIVE_THRESHOLD <= 0.5) }" || { echo "false-positive threshold must be <= 0.5" >&2; exit 2; }
[[ "$GATEWAY_PORT" =~ ^[0-9]+$ ]] || { echo "invalid ARX_GATEWAY_PORT '$GATEWAY_PORT'" >&2; exit 2; }
if (( GATEWAY_PORT <= VLA_PORT + ROLLOUTS )); then
  echo "ARX_GATEWAY_PORT=$GATEWAY_PORT overlaps VLA pool ${VLA_PORT}..$((VLA_PORT + ROLLOUTS - 1)); choose a disjoint port" >&2
  exit 2
fi

# Return one GPU id per server. Prefer idle devices; when demand exceeds idle
# capacity, rank all devices by used VRAM (ascending). CUDA_VISIBLE_DEVICES is
# set independently for each server, so each process has an isolated device.
select_gpus() {
  local count="$1"
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    printf '%s\n' "$(seq 0 $((count - 1)))"
    return
  fi
  mapfile -t rows < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', *' '{print $1 ":" $2 ":" $3}' | sort -t: -k2,2n -k3,3n)
  ((${#rows[@]} >= count)) || { echo "need $count GPUs, found ${#rows[@]}" >&2; exit 2; }
  for row in "${rows[@]:0:count}"; do echo "${row%%:*}"; done
}
mapfile -t SERVER_GPUS < <(select_gpus "$ROLLOUTS")

validate_gpu_list() {
  local value="$1"
  [[ -z "$value" || "$value" =~ ^[0-9]+(,[0-9]+)*$ ]] || {
    echo "invalid GPU list '$value' (expected e.g. 0 or 0,1)" >&2
    exit 2
  }
}

validate_gpu_list "$VLA_GPU"
validate_gpu_list "$SIM_GPU"
[[ "$SIM_EGL_DEVICE_ID" =~ ^[0-9]+$ ]] || {
  echo "invalid ARX_SIM_EGL_DEVICE_ID '$SIM_EGL_DEVICE_ID'" >&2
  exit 2
}

[[ -n "${CODEX_API_KEY:-}" ]] || { echo "CODEX_API_KEY is required" >&2; exit 2; }
[[ -d "$SCENES" ]] || { echo "scene root does not exist: $SCENES" >&2; exit 2; }
[[ -f "$SCENES/scenes.json" ]] || { echo "missing scenes.json: $SCENES" >&2; exit 2; }
[[ -f "$CALIBRATION" ]] || { echo "calibration does not exist: $CALIBRATION" >&2; exit 2; }
if [[ -n "$PRM_CONFIG" && ! -f "$PRM_CONFIG" ]]; then
  echo "PRM config does not exist: $PRM_CONFIG" >&2
  exit 2
fi
[[ ! -e "$CAMPAIGN" ]] || { echo "campaign output already exists: $CAMPAIGN" >&2; exit 2; }

export CODEX_BASE_URL="${CODEX_BASE_URL:-https://kitcoding.com/v1}"
export OPENAI_API_KEY="$CODEX_API_KEY"
export OPENAI_BASE_URL="$CODEX_BASE_URL"

ZEVA_PID=""
cleanup() {
  for pid in "${PIDS[@]:-}"; do kill "$pid" 2>/dev/null || true; done
  for pid in "${PIDS[@]:-}"; do wait "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT INT TERM

if [[ "${ARX_START_ZEVA:-0}" == 1 ]]; then
  PIDS=()
  for ((i=0; i<ROLLOUTS; i++)); do
    port=$((VLA_PORT + i)); gpu="${VLA_GPU:-${SERVER_GPUS[$i]}}"
    env CUDA_VISIBLE_DEVICES="$gpu" HOST="$VLA_HOST" PORT="$port" \
      ZEVA_OUTPUT_DIR="$ROOT/zeva-arx-$port" "$ROOT/scripts/deployment/start_zeva_arx_task7_server.sh" \
      >"$ROOT/zeva-arx-$port.log" 2>&1 & PIDS+=("$!")
    echo "started Zeva PID=${PIDS[-1]} endpoint=$VLA_HOST:$port gpu=$gpu"
  done
  ZEVA_PID="${PIDS[0]}"
fi

PREPARE_ARGS=()
if [[ -n "$PRM_CONFIG" ]]; then
  PREPARE_ARGS+=(--prm-config "$PRM_CONFIG")
fi
if [[ -n "${ARX_TRAIN_SCENE_IDS:-}" ]]; then
  PREPARE_ARGS+=(--train-scene-ids "$ARX_TRAIN_SCENE_IDS")
fi
"$PYTHON" "$ROOT/scripts/evolution/prepare_arx_campaign.py" \
  "${PREPARE_ARGS[@]}" \
  --scenes-root "$SCENES" \
  --output "$CAMPAIGN" \
  --sim-backend "$SIM_BACKEND" \
  --privileged \
  --calibration "$CALIBRATION" \
  --gateway-port "$GATEWAY_PORT" \
  --vla-server-count "$ROLLOUTS" \
  --seeds-per-scene "$SEEDS_PER_SCENE" \
  --prompt-mode "$PROMPT_MODE" \
  --false-positive-threshold "$FALSE_POSITIVE_THRESHOLD"

echo "campaign=$CAMPAIGN"
[[ -n "$PRM_CONFIG" ]] && echo "offline_prm_config=$PRM_CONFIG"
echo "vla=$VLA_HOST:$VLA_PORT"
[[ -n "$VLA_GPU" ]] && echo "vla_gpu=$VLA_GPU"
[[ -n "$SIM_GPU" ]] && echo "sim_gpu=$SIM_GPU sim_gl=$SIM_GL sim_egl_device_id=$SIM_EGL_DEVICE_ID"

WORKER_ENV=(env)
if [[ -n "$SIM_GPU" ]]; then
  WORKER_ENV+=("CUDA_VISIBLE_DEVICES=$SIM_GPU")
  WORKER_ENV+=("MUJOCO_GL=$SIM_GL")
  if [[ "$SIM_GL" == egl ]]; then
    WORKER_ENV+=("MUJOCO_EGL_DEVICE_ID=$SIM_EGL_DEVICE_ID")
  fi
fi

exec "$PYTHON" "$ROOT/scripts/evolution/run_campaign.py" \
  --manifest "$CAMPAIGN/manifest.json" \
  --root "$CAMPAIGN/state" \
  --queue-root "$CAMPAIGN/queue" \
  --tool-catalog "$CAMPAIGN/tool-catalog.json" \
  --workers "$WORKERS" \
  --model gpt-6-astra \
  --poll-s 5 \
  --max-generations "$MAX_GENERATIONS" \
  --worker-command \
  "${WORKER_ENV[@]}" "$PYTHON" -m zetta.evolution.cli worker \
    --queue-root "{queue_root}" \
    --host "{host}" \
    --poll-s 2 \
    --concurrency "$ROLLOUTS"
