"""Image-only TRELLIS.2 mesh/PBR initialization; no scene or physics inference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, default=Path('runs/trellis-kettle-smoke/input/kettle_rgba.png'))
    parser.add_argument('--output', type=Path, default=Path('runs/trellis2-kettle-smoke/output'))
    parser.add_argument('--trellis-root', type=Path, default=Path('/opt/external/TRELLIS.2'))
    parser.add_argument('--model', type=Path, default=Path('/opt/external/trellis2-runtime/huggingface/TRELLIS.2-4B'))
    parser.add_argument('--encoder', default='facebook/dinov3-vitl16-pretrain-lvd1689m')
    parser.add_argument('--pipeline-type', choices=['512', '1024', '1024_cascade', '1536_cascade'], default='512')
    parser.add_argument('--texture-size', type=int, default=1024)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    os.environ.setdefault('ATTN_BACKEND', 'xformers')
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    os.environ['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get('PATH', '')
    sys.path.insert(0, str(args.trellis_root.resolve()))
    import numpy as np
    import torch
    import trimesh
    from PIL import Image
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    import o_voxel
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA-capable GPU is required')
    image = Image.open(args.image).convert('RGBA')
    if image.getextrema()[3][0] == 255:
        raise ValueError('Provide an isolated RGBA object image with a background mask')
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.model / 'pipeline.json').read_text())
    # The pipeline constructor eagerly instantiates the background remover.
    # An explicit mask makes that gated model unnecessary; retain upstream preprocessing.
    from trellis2.pipelines import rembg
    class MaskProvided:
        def __init__(self, **kwargs):
            pass
        def to(self, *args):
            pass
        def cpu(self):
            pass
        def __call__(self, image):
            raise RuntimeError('Background removal is disabled: supply a masked RGBA image')
    rembg.MaskProvided = MaskProvided
    config['args']['rembg_model'] = {'name': 'MaskProvided', 'args': {}}
    config['args']['image_cond_model']['args']['model_name'] = args.encoder
    decoder = Path('/opt/external/trellis-model-cache/hub/models--microsoft--TRELLIS-image-large/snapshots/25e0d31ffbebe4b5a97464dd851910efc3002d96/ckpts/ss_dec_conv3d_16l8_fp16')
    if decoder.with_suffix('.safetensors').is_file():
        config['args']['models']['sparse_structure_decoder'] = str(decoder)
    # Resolve model paths explicitly so upstream does not mask loading errors with a hub fallback.
    for name, value in config['args']['models'].items():
        if value.startswith('ckpts/'):
            config['args']['models'][name] = str((args.model / value).resolve())
    config_path = args.output.resolve() / 'pipeline_resolved.json'
    config_path.write_text(json.dumps(config, indent=2) + '\n')
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained(str(args.model), config_file=os.path.relpath(config_path, args.model))
    pipeline.cuda()
    conditioning = pipeline.preprocess_image(image)
    conditioning.save(args.output / 'conditioning.png')
    mesh = pipeline.run(conditioning, seed=args.seed, pipeline_type=args.pipeline_type, preprocess_image=False)[0]
    trimesh.Trimesh(mesh.vertices.cpu().numpy(), mesh.faces.cpu().numpy(), process=False).export(args.output / 'mesh_raw_z_up.ply')
    mesh.simplify(16777216)
    glb = o_voxel.postprocess.to_glb(vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs,
        coords=mesh.coords, attr_layout=mesh.layout, voxel_size=mesh.voxel_size,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], decimation_target=100000,
        texture_size=args.texture_size, remesh=True, remesh_band=1, remesh_project=0, verbose=True)
    glb.export(args.output / 'mesh.glb')
    loaded = trimesh.load(args.output / 'mesh.glb', force='mesh')
    assert len(loaded.faces) and np.isfinite(loaded.vertices).all()
    assert loaded.visual.uv is not None and loaded.visual.material.baseColorTexture is not None
    metadata = dict(model=str(args.model), encoder=args.encoder, seed=args.seed, pipeline_type=args.pipeline_type,
        input=str(args.image.resolve()), input_sha256=hashlib.sha256(args.image.read_bytes()).hexdigest(),
        trellis_commit=subprocess.check_output(['git', '-C', str(args.trellis_root), 'rev-parse', 'HEAD'], text=True).strip(),
        torch=torch.__version__, vertices=len(loaded.vertices), faces=len(loaded.faces), bounds=loaded.bounds.tolist(),
        texture_size=args.texture_size, role='Image-only visual mesh/PBR initialization; fit scale, pose, collision and physics downstream')
    (args.output / 'mesh_manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
