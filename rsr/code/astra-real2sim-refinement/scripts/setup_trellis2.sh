#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
export TRELLIS2_ENV=${TRELLIS2_ENV:-/opt/external/trellis2-runtime/venv}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.4}
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-9.0}
export MAX_JOBS=${MAX_JOBS:-4}
export UV_CACHE_DIR=${UV_CACHE_DIR:-/opt/external/trellis2-runtime/uv-cache}
export TMPDIR=${TMPDIR:-/tmp}
SRC=/opt/external/trellis2-runtime/sources
mkdir -p "$SRC"
if [[ ! -x "$TRELLIS2_ENV/bin/python" ]]; then
    uv venv --python /home/user/miniconda3/envs/trellis/bin/python "$TRELLIS2_ENV"
fi
export PATH="$TRELLIS2_ENV/bin:$CUDA_HOME/bin:$PATH"
if ! python -c 'import torch,xformers; assert torch.__version__.split("+")[0] == "2.6.0" and torch.version.cuda == "12.4"' >/dev/null 2>&1; then
    uv pip install --python "$TRELLIS2_ENV/bin/python" torch==2.6.0 torchvision==0.21.0 xformers==0.0.29.post3 --index-url "${TRELLIS2_TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"
fi
uv pip install --python "$TRELLIS2_ENV/bin/python" 'numpy<2' pillow imageio imageio-ffmpeg tqdm easydict opencv-python-headless ninja trimesh 'transformers>=4.56,<5' tensorboard pandas lpips zstandard kornia timm scipy setuptools wheel huggingface-hub einops
uv pip install --python "$TRELLIS2_ENV/bin/python" "$ROOT/.runtime/trellis-utils3d"
for item in 'nvdiffrast https://github.com/NVlabs/nvdiffrast.git v0.4.0' 'nvdiffrec https://github.com/JeffreyXiang/nvdiffrec.git renderutils' 'CuMesh https://github.com/JeffreyXiang/CuMesh.git main' 'FlexGEMM https://github.com/JeffreyXiang/FlexGEMM.git main'; do
    read -r name url branch <<< "$item"
    if [[ ! -d "$SRC/$name" ]]; then
        git clone --recursive --branch "$branch" "$url" "$SRC/$name"
    fi
    uv pip install --python "$TRELLIS2_ENV/bin/python" --no-build-isolation "$SRC/$name"
done
if [[ ! -d "$SRC/o-voxel" ]]; then
    cp -r /opt/external/TRELLIS.2/o-voxel "$SRC/o-voxel"
fi
if [[ ! -f "$SRC/o-voxel/third_party/eigen/Eigen/Core" ]]; then
    git clone --depth 1 https://gitlab.com/libeigen/eigen.git "$SRC/o-voxel/third_party/eigen"
fi
uv pip install --python "$TRELLIS2_ENV/bin/python" plyfile
# CuMesh/FlexGEMM are already installed above; avoid rebuilding their Git URLs.
uv pip install --python "$TRELLIS2_ENV/bin/python" --no-build-isolation --no-deps "$SRC/o-voxel"
