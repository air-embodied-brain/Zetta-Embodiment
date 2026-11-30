#!/usr/bin/env bash
# Image-only smoke test; all generated files stay separate from the v1 results.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.4}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export HF_HOME=${HF_HOME:-/opt/external/trellis2-runtime/huggingface}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/opt/external/trellis2-runtime/extensions}
export ATTN_BACKEND=xformers
export PATH=/opt/external/trellis2-runtime/venv/bin:$CUDA_HOME/bin:$PATH
python scripts/trellis2_initialize_mesh.py \
  --encoder /opt/external/trellis2-runtime/huggingface/dinov3-vitl16 \
  --pipeline-type 512 --texture-size 1024 "$@"
