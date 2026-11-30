#!/usr/bin/env bash
# Reentrant 5-object x 4-model mesh generation comparison.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
MODEL_V1=/opt/external/trellis-model-cache/hub/models--microsoft--TRELLIS-image-large/snapshots/25e0d31ffbebe4b5a97464dd851910efc3002d96
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.4}
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-9.0}
export MAX_JOBS=${MAX_JOBS:-4}
export HF_HUB_OFFLINE=1
export TORCH_HOME="$ROOT/.runtime/trellis-cache/torch"
export U2NET_HOME="$ROOT/.runtime/trellis-cache/rembg"
export HF_HOME=/opt/external/trellis2-runtime/huggingface
export TORCH_EXTENSIONS_DIR=/opt/external/trellis2-runtime/extensions
for name in kettle cup charger multimeter pen; do
    input="runs/trellis-assets/input/$name/object_rgba.png"
    for variant in trellis1 trellis2-512 trellis2-1024 trellis2-1536; do
        output="runs/trellis-assets/output/$name/$variant"
        mkdir -p "$output"
        if [[ -s "$output/mesh.glb" && -s "$output/mesh_manifest.json" ]]; then
            echo "Skipping completed $name $variant"
            continue
        fi
        echo "Starting $name $variant at $(date -u +%FT%TZ)"
        if [[ "$variant" == trellis1 ]]; then
            "$ROOT/.runtime/trellis-venv/bin/python" scripts/trellis_initialize_mesh.py \
                --model "$MODEL_V1" --image "$input" --output "$output" \
                > "$output/generation.log" 2>&1
        else
            resolution=${variant#trellis2-}
            pipeline_type="$resolution"
            if [[ "$resolution" != 512 ]]; then pipeline_type="${resolution}_cascade"; fi
            bash "$ROOT"/scripts/test_trellis2_kettle.sh \
                --image "$input" --output "$output" --pipeline-type "$pipeline_type" \
                > "$output/generation.log" 2>&1
        fi
        "$ROOT/.runtime/blender-4.5.3-linux-x64/blender" -b \
            --python scripts/preview_trellis_mesh.py -- "$output/mesh.glb" "$output/preview.png" \
            > "$output/preview.log" 2>&1
        echo "Completed $name $variant at $(date -u +%FT%TZ)"
    done
done
