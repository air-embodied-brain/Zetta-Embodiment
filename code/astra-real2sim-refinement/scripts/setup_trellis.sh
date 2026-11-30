#!/usr/bin/env bash
# Isolated image-to-textured-mesh runtime; does not modify the scene environment.
set -euo pipefail
cd "$(dirname "$0")/.."
export TMPDIR=${TMPDIR:-/tmp}
export UV_CACHE_DIR=${UV_CACHE_DIR:-/tmp/trellis-uv-cache}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.4}
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-9.0}
export MAX_JOBS=${MAX_JOBS:-4}
TRELLIS_PYTHON=${TRELLIS_PYTHON:-/home/user/miniconda3/envs/trellis/bin/python}
if [[ ! -x .runtime/trellis-venv/bin/python ]]; then
    uv venv --python "$TRELLIS_PYTHON" .runtime/trellis-venv
fi
uv pip install --python .runtime/trellis-venv/bin/python \
    torch==2.4.0 torchvision==0.19.0 xformers==0.0.27.post2 'numpy<2' \
    pillow imageio imageio-ffmpeg tqdm easydict opencv-python-headless scipy ninja \
    'rembg[cpu]' trimesh open3d xatlas pyvista pymeshfix igraph 'transformers<5' \
    spconv-cu120 plyfile setuptools wheel
uv pip install --python .runtime/trellis-venv/bin/python kaolin==0.17.0 \
    --find-links https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.0_cu121.html
if [[ ! -d .runtime/trellis-utils3d ]]; then
    git clone https://github.com/EasternJournalist/utils3d.git .runtime/trellis-utils3d
fi
git -C .runtime/trellis-utils3d checkout 9a4eb15e4021b67b12c460c7057d642626897ec8
if [[ ! -d .runtime/trellis-nvdiffrast ]]; then
    git clone --branch v0.3.3 https://github.com/NVlabs/nvdiffrast.git .runtime/trellis-nvdiffrast
fi
if [[ ! -d .runtime/trellis-mip-splatting ]]; then
    git clone --recursive https://github.com/autonomousvision/mip-splatting.git .runtime/trellis-mip-splatting
fi
uv pip install --python .runtime/trellis-venv/bin/python --no-build-isolation \
    .runtime/trellis-utils3d .runtime/trellis-nvdiffrast \
    .runtime/trellis-mip-splatting/submodules/diff-gaussian-rasterization
