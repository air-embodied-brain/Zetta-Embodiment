#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
BLENDER=.runtime/blender-4.5.3-linux-x64/blender
count=0
for name in kettle cup charger multimeter pen; do
    for variant in trellis1 trellis2-512 trellis2-1024 trellis2-1536; do
        directory="runs/trellis-assets/output/$name/$variant"
        "$BLENDER" -b --python scripts/convert_trellis_glb_to_blend.py -- \
            "$directory/mesh.glb" "$directory/mesh.blend" > "$directory/blend_conversion.log" 2>&1
        "$BLENDER" -b "$directory/mesh.blend" --python scripts/verify_trellis_blend.py \
            > "$directory/blend_verification.log" 2>&1
        count=$((count + 1))
        echo "Verified $count/20: $name $variant"
    done
done
