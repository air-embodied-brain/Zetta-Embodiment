"""Run actual pretrained multi-view reconstruction on identical RGB triplets.

No simulation geometry, trajectory fitting, depth completion, or per-frame scale
normalization is used. All outputs are retained before confidence filtering.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for entry in [ROOT/".runtime/reconstruction_deps",
              ROOT/".runtime/reconstruction_sources/Pi3",
              ROOT/".runtime/reconstruction_sources/Depth-Anything-3/src",
              ROOT/".runtime/reconstruction_sources/vggt"]:
    sys.path.insert(0, str(entry))
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT/".runtime/reconstruction_mpl"))
os.environ.setdefault("XDG_CONFIG_HOME", str(ROOT/".runtime/reconstruction_config"))

import cv2
import numpy as np
import torch
from PIL import Image

def as_numpy(x):
    return x.detach().float().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)

def homogenize(ex):
    ex = as_numpy(ex)
    if ex.shape[-2:] == (4, 4):
        return ex
    out = np.broadcast_to(np.eye(4, dtype=np.float32), (len(ex), 4, 4)).copy()
    out[:, :3, :] = ex
    return out

def unproject(depth, intrinsics, c2w):
    n, h, w = depth.shape
    y, x = np.mgrid[:h, :w]
    pix = np.stack((x, y, np.ones_like(x)), -1).astype(np.float32)
    ray = np.einsum("nij,hwj->nhwi", np.linalg.inv(intrinsics), pix)
    local = ray * depth[..., None]
    return np.einsum("nij,nhwj->nhwi", c2w[:, :3, :3], local) + c2w[:, None, None, :3, 3]

def image_tensor(paths, width=518):
    # Preserve the full view; round height to a ViT patch multiple. No crop.
    imgs = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        height = round(im.height * width/im.width/14)*14
        imgs.append(np.asarray(im.resize((width, height), Image.Resampling.BICUBIC)))
    colors = np.stack(imgs)
    x = torch.from_numpy(colors.copy()).permute(0, 3, 1, 2).float()/255
    return x.cuda(), colors

def fit_intrinsics_from_local(local):
    # Pi3X produces camera-space point maps rather than explicit intrinsics.
    # Least squares estimates only the pinhole projection used for display.
    n, h, w, _ = local.shape
    yy, xx = np.mgrid[:h, :w]
    ks = []
    residuals = []
    for v in range(n):
        p = local[v].reshape(-1, 3).astype(np.float64)
        valid = np.isfinite(p).all(1) & (p[:, 2] > 1e-6)
        ids = np.flatnonzero(valid)[::8]
        coords = p[ids, :2]/p[ids, 2:]
        k = np.eye(3, dtype=np.float32)
        errors = []
        for d, pixels in enumerate([xx.ravel()[ids], yy.ravel()[ids]]):
            a = np.column_stack((coords[:, d], np.ones(len(ids))))
            coeff, *_ = np.linalg.lstsq(a, pixels, rcond=None)
            k[d, d], k[d, 2] = coeff
            errors.append(float(np.sqrt(np.mean((a@coeff-pixels)**2))))
        ks.append(k); residuals.append(errors)
    return np.array(ks), residuals

def load_model(name, modeldir):
    if name == "da3":
        from depth_anything_3.api import DepthAnything3
        return DepthAnything3.from_pretrained(str(modeldir)).cuda().eval()
    if name == "pi3x":
        from pi3.models.pi3x import Pi3X
        return Pi3X.from_pretrained(str(modeldir)).cuda().eval()
    from vggt.models.vggt import VGGT
    return VGGT.from_pretrained(str(modeldir)).cuda().eval()

def infer(name, model, paths):
    extra = {}
    with torch.inference_mode():
        if name == "da3":
            pred = model.inference([str(p) for p in paths], process_res=504,
                                   ref_view_strategy="first", infer_gs=False)
            c2w = np.linalg.inv(homogenize(pred.extrinsics))
            k = np.asarray(pred.intrinsics)
            points = unproject(np.asarray(pred.depth), k, c2w)
            conf = np.asarray(pred.conf)
            colors = np.asarray(pred.processed_images).astype(np.uint8)
        else:
            x, colors = image_tensor(paths)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x[None])
            if name == "pi3x":
                points = as_numpy(pred["points"])[0]
                local = as_numpy(pred["local_points"])[0]
                c2w = as_numpy(pred["camera_poses"])[0]
                conf = as_numpy(pred["conf"].sigmoid())[0, ..., 0]
                k, errors = fit_intrinsics_from_local(local)
                extra["display_intrinsic_fit_rmse_px"] = errors
            else:
                from vggt.utils.pose_enc import pose_encoding_to_extri_intri
                ex, ix = pose_encoding_to_extri_intri(pred["pose_enc"].float(), x.shape[-2:])
                c2w = np.linalg.inv(homogenize(as_numpy(ex)[0]))
                k = as_numpy(ix)[0]
                depth = as_numpy(pred["depth"])[0, ..., 0]
                points = unproject(depth, k, c2w)
                conf = as_numpy(pred["depth_conf"])[0]
    # The front camera is fixed in the recording. Express every prediction in
    # that camera's frame; keep the model's scale drift visible and uncorrected.
    world_to_front = np.linalg.inv(c2w[0])
    points_front = np.einsum("ij,nhwj->nhwi", world_to_front[:3, :3], points) + world_to_front[:3, 3]
    cameras_front = world_to_front[None] @ c2w
    return dict(points=points_front.astype(np.float32), colors=colors,
                confidence=conf.astype(np.float32), intrinsics=k.astype(np.float32),
                cameras=cameras_front.astype(np.float32),
                raw_world_to_front=world_to_front.astype(np.float32)), extra

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["da3", "pi3x", "vggt"])
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--episodes", nargs="+", type=int)
    p.add_argument("--max-frames", type=int)
    a = p.parse_args()
    torch.manual_seed(0); np.random.seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    modeldir = ROOT/"models/reconstruction"/a.model
    manifest = json.loads((a.inputs/"manifest.json").read_text())
    a.output.mkdir(parents=True, exist_ok=True)
    model = load_model(a.model, modeldir)
    summary = {"model": a.model, "method": "independent synchronized three-view reconstruction per timestamp",
               "scale_alignment": "none; predictions only expressed in front camera frame",
               "input_manifest_sha256": hashlib.sha256((a.inputs/"manifest.json").read_bytes()).hexdigest(),
               "checkpoint": str(modeldir), "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name(), "frames": []}
    for ep in manifest["episodes"]:
        eid = ep["episode_id"]
        if a.episodes and eid not in a.episodes: continue
        out = a.output/f"episode_{eid:06d}"; out.mkdir(exist_ok=True)
        for frame in ep["frame_indices"][:a.max_frames]:
            dest = out/f"{frame:06d}.npz"
            side = out/f"{frame:06d}.json"
            if dest.exists() and side.exists():
                summary["frames"].append(json.loads(side.read_text())); continue
            paths = [a.inputs/f"episode_{eid:06d}"/v/f"{frame:06d}.png" for v in manifest["views"]]
            start = time.monotonic()
            result, extra = infer(a.model, model, paths)
            torch.cuda.synchronize()
            finite = np.isfinite(result["points"]).all(-1)
            row = dict(episode_id=eid, frame_index=frame, seconds=frame/manifest["source_fps"],
                       inference_seconds=time.monotonic()-start, shape=list(result["points"].shape),
                       finite_fraction=float(finite.mean()),
                       confidence_percentiles=np.nanpercentile(result["confidence"], [0,10,50,90,100]).tolist(),
                       front_median_depth=float(np.nanmedian(result["points"][0,...,2])),
                       camera_centers=result["cameras"][:,:3,3].tolist(), **extra)
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **result); tmp.replace(dest)
            side.write_text(json.dumps(row, indent=2))
            summary["frames"].append(row)
            print(json.dumps(row), flush=True)
            (a.output/"summary.json").write_text(json.dumps(summary, indent=2))
    (a.output/"summary.json").write_text(json.dumps(summary, indent=2))
    print("COMPLETE", a.model, len(summary["frames"]), flush=True)

if __name__ == "__main__":
    main()
