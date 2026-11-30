"""Render the initial RTC scene with the 2026-10-24 RGB camera profiles."""
import hashlib
import json
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/pi05_aligned_test_20261024_v4_rtc/episode_000000"
PROFILE = ROOT / "calibration-object-pose-20261024/object-pose/stage2/flange_v2_gp070_20261024_results/rgbd_profiles.json"
OUT = ROOT / "runs/pi05_aligned_test_20261024_v4_rtc_gp070_camera_render"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def maps(profile, size):
    import numpy as np
    width, height = size
    k = np.asarray(profile["camera_matrix"], dtype=np.float64)
    k1, k2, p1, p2, k3 = np.asarray(profile["dist_coeffs"], dtype=np.float64)
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    xd = (u - k[0, 2]) / k[0, 0]
    yd = (v - k[1, 2]) / k[1, 1]
    x, y = xd.copy(), yd.copy()
    for _ in range(8):
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        x_dist = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        y_dist = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x += xd - x_dist
        y += yd - y_dist
    return (k[0, 0] * x + k[0, 2]).astype(np.float32), (k[1, 1] * y + k[1, 2]).astype(np.float32)


def remap(image, map_x, map_y):
    import numpy as np
    height, width = image.shape[:2]
    x0 = np.floor(map_x).astype(np.int32)
    y0 = np.floor(map_y).astype(np.int32)
    dx = map_x - x0
    dy = map_y - y0
    valid = (x0 >= 0) & (y0 >= 0) & (x0 + 1 < width) & (y0 + 1 < height)
    x0 = np.clip(x0, 0, width - 2)
    y0 = np.clip(y0, 0, height - 2)
    a = image[y0, x0].astype(np.float32)
    b = image[y0, x0 + 1].astype(np.float32)
    c = image[y0 + 1, x0].astype(np.float32)
    d = image[y0 + 1, x0 + 1].astype(np.float32)
    dx = dx[..., None]
    dy = dy[..., None]
    out = (a * (1 - dx) + b * dx) * (1 - dy) + (c * (1 - dx) + d * dx) * dy
    out[~valid] = 0
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    from isaacsim import SimulationApp

    app = SimulationApp({
        "headless": True,
        "renderer": "RaytracedLighting",
        "active_gpu": 2,
        "multi_gpu": False,
        "fast_shutdown": True,
    })
    try:
        import numpy as np
        from PIL import Image, ImageDraw
        import omni.usd
        import omni.timeline
        import omni.replicator.core as rep
        from pxr import UsdGeom

        config = json.loads((RUN / "isaacsim.json").read_text())
        profiles = json.loads(PROFILE.read_text())["cameras"]
        profile_for_view = {"front": "head", "left_wrist": "left_wrist", "right_wrist": "right_wrist"}
        scene_hash = digest(RUN / "scene.usd")
        omni.usd.get_context().open_stage(str(RUN / "scene.usd"))
        omni.timeline.get_timeline_interface().stop()
        for _ in range(10):
            app.update()
        stage = omni.usd.get_context().get_stage()
        cache = UsdGeom.XformCache()
        images = {}
        report = {}
        semantic = {"front": "front_rgb", "left_wrist": "left_rgb", "right_wrist": "right_rgb"}
        scene_views = {"front": "front_rgb", "left_wrist": "left_rgb", "right_wrist": "right_rgb"}
        attached = []
        for name, view in scene_views.items():
            profile = profiles[profile_for_view[name]]["effective_rgb"]
            path = config["camera_prims"][view]
            camera = stage.GetPrimAtPath(path)
            if not camera or not camera.IsValid():
                raise ValueError(f"missing camera prim: {path}")
            world = np.asarray(cache.GetLocalToWorldTransform(camera))
            product = rep.create.render_product(path, (640, 480))
            annotator = rep.AnnotatorRegistry.get_annotator("rgb")
            annotator.attach([product])
            attached.append(annotator)
            report[name] = {"prim": path, "camera_world_matrix_usd": world.tolist(),
                            "profile_serial": profile["serial"],
                            "K": profile["camera_matrix"],
                            "distortion": profile["dist_coeffs"],
                            "distortion_model": profile["model"]}

        for _ in range(8):
            rep.orchestrator.step(rt_subframes=8, delta_time=0.0, pause_timeline=True)
        for (name, view), annotator in zip(scene_views.items(), attached):
            raw = np.asarray(annotator.get_data())[:, :, :3].astype(np.uint8)
            if raw.shape != (480, 640, 3) or raw.std() < 1:
                raise RuntimeError(f"invalid render for {name}: shape={raw.shape}, std={raw.std()}")
            map_x, map_y = maps(profiles[profile_for_view[name]]["effective_rgb"], (640, 480))
            calibrated = remap(raw, map_x, map_y)
            Image.fromarray(raw).save(OUT / f"{name}_pinhole.png")
            Image.fromarray(calibrated).save(OUT / f"{name}_gp070_rgb.png")
            images[name] = calibrated
            report[name]["pinhole_std"] = float(raw.std())
            report[name]["gp070_rgb_std"] = float(calibrated.std())
            report[name]["render_resolution"] = [640, 480]
            report[name]["raster_transform"] = "Inverse-sampled forward-Brown distortion on the pinhole render; no legacy pixel mapping applied"
            annotator.detach()

        grid = Image.new("RGB", (1280, 1500), "white")
        draw = ImageDraw.Draw(grid)
        for row, name in enumerate(scene_views):
            for col, suffix in enumerate(("pinhole", "gp070_rgb")):
                label = "native pinhole" if col == 0 else "2026-10-24 fitted RGB"
                draw.text((col * 640 + 8, row * 500 + 8), f"{name} / {label}", fill="black")
                image_path = OUT / f"{name}_{suffix}.png"
                grid.paste(Image.open(image_path), (col * 640, row * 500 + 28))
        grid.save(OUT / "initial_scene_comparison.png")
        if digest(RUN / "scene.usd") != scene_hash:
            raise RuntimeError("source USD changed during render")
        report["render_scope"] = {
            "initial_scene": str(RUN / "scene.usd"),
            "scene_usd_sha256_unchanged": scene_hash,
            "new_rgb_profile": str(PROFILE),
            "new_flange_extrinsics_applied": False,
            "reason": "The delivery targets R5 link6 flange poses and does not define compatible scene camera-parent transforms.",
            "physics_advanced": False,
            "legacy_per_camera_pixel_mapping_applied": False,
            "depth_rendered": False,
        }
        (OUT / "render_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(OUT / "initial_scene_comparison.png", flush=True)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
