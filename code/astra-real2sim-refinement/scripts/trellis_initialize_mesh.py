"""Image-only TRELLIS adapter. Run with the isolated TRELLIS Python environment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trellis-root", type=Path, default=Path("/opt/external/TRELLIS"))
    parser.add_argument("--model", default="microsoft/TRELLIS-image-large")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--texture-size", type=int, default=1024)
    args = parser.parse_args()
    # CUDA extension compilation invokes ninja from the active Python environment.
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    os.environ.setdefault("ATTN_BACKEND", "xformers")
    os.environ.setdefault("SPCONV_ALGO", "native")
    sys.path.insert(0, str(args.trellis_root.resolve()))
    import numpy as np
    import torch
    import trimesh
    from PIL import Image
    from trellis.pipelines import TrellisImageTo3DPipeline
    from trellis.utils import postprocessing_utils

    if not torch.cuda.is_available():
        raise RuntimeError("TRELLIS requires CUDA; run on the GPU host outside the sandbox")
    args.output.mkdir(parents=True, exist_ok=True)
    pipeline = TrellisImageTo3DPipeline.from_pretrained(args.model)
    pipeline.cuda()
    image = pipeline.preprocess_image(Image.open(args.image))
    image.save(args.output / "conditioning.png")
    outputs = pipeline.run(image, seed=args.seed, formats=["mesh", "gaussian"], preprocess_image=False)
    raw = outputs["mesh"][0]
    trimesh.Trimesh(raw.vertices.cpu().numpy(), raw.faces.cpu().numpy()).export(args.output / "mesh_raw_z_up.ply")
    mesh = postprocessing_utils.to_glb(outputs["gaussian"][0], raw, simplify=0.95,
                                      texture_size=args.texture_size)
    mesh.export(args.output / "mesh.glb")
    mesh.visual.material.baseColorTexture.save(args.output / "base_color.png")
    loaded = trimesh.load(args.output / "mesh.glb", force="mesh")
    if not len(loaded.faces) or not np.isfinite(loaded.vertices).all():
        raise RuntimeError("Generated mesh is empty or nonfinite")
    metadata = dict(model=args.model, seed=args.seed, input=str(args.image.resolve()),
                    input_sha256=hashlib.sha256(args.image.read_bytes()).hexdigest(),
                    trellis_commit=subprocess.check_output(["git", "-C", str(args.trellis_root), "rev-parse", "HEAD"], text=True).strip(),
                    torch=torch.__version__, vertices=len(loaded.vertices), faces=len(loaded.faces),
                    bounds=loaded.bounds.tolist(), texture_size=args.texture_size,
                    coordinates="GLB: y-up, normalized arbitrary units; raw PLY: z-up",
                    role="visual mesh initialization only; scale, pose, collision, mass and physics require downstream fitting")
    (args.output / "mesh_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
