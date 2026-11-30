"""Calibrated Isaac Sim RGB-D capture; depth is the only new render product."""

from __future__ import annotations

import numpy as np


def camera_warp_maps(camera, reference, output_size=(320, 240), render_K=None):
    width, height = output_size
    K = np.asarray(reference["K"], dtype=np.float64)
    A = np.asarray(camera["recorded_rgb_geometry"]["recorded_pixel_from_reference_pixel"], dtype=np.float64)
    yy, xx = np.mgrid[:height, :width]
    rw, rh = camera["recorded_rgb_geometry"].get("recorded_size", [640, 480])
    recorded = np.stack([xx.ravel() * rw / width, yy.ravel() * rh / height,
                         np.ones(xx.size)], axis=1)
    ref_h = recorded @ np.linalg.inv(A).T
    pixels = ref_h[:, :2] / ref_h[:, 2:3]
    x = (pixels[:, 0] - K[0, 2]) / K[0, 0]
    y = (pixels[:, 1] - K[1, 2]) / K[1, 1]
    r2 = x*x + y*y
    k1, k2, p1, p2, k3 = reference["distortion_coefficients"]
    radial = 1 + k1*r2 + k2*r2*r2 + k3*r2*r2*r2
    ray_x = x*radial + 2*p1*x*y + p2*(r2 + 2*x*x)
    ray_y = y*radial + 2*p2*x*y + p1*(r2 + 2*y*y)
    projection = K if render_K is None else np.asarray(render_K, dtype=np.float64)
    map_x = (ray_x*projection[0, 0] + projection[0, 2]).reshape(height, width).astype(np.float32)
    map_y = (ray_y*projection[1, 1] + projection[1, 2]).reshape(height, width).astype(np.float32)
    return map_x, map_y


def camera_reference_intrinsics(calibration, view):
    camera = calibration["cameras"][view]
    binding = camera["recorded_rgb_geometry"].get("reference_intrinsics")
    if binding == f"cameras.{view}.reference_rgb_intrinsics":
        return camera["reference_rgb_intrinsics"]
    return calibration["shared_reference_rgb_intrinsics"]


def camera_render_geometry(camera, reference):
    size = tuple(camera["recorded_rgb_geometry"].get("recorded_size", [640, 480]))
    x, y = camera_warp_maps(camera, reference, size, np.eye(3))
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("camera calibration generates nonfinite rays")
    focal = max(float(reference["K"][0][0]), float(reference["K"][1][1]))
    half_w = int(np.ceil(float(np.abs(x).max()) * focal)) + 2
    half_h = int(np.ceil(float(np.abs(y).max()) * focal)) + 2
    return {"resolution": [2*half_w, 2*half_h],
            "K": [[focal, 0, half_w], [0, focal, half_h], [0, 0, 1]]}


class RgbdObserver:
    """Capture the three calibrated camera streams from an active session."""

    def __init__(self, session):
        self.session = session
        self.products = {}
        self.annotators = {}
        self.warp_maps = {}

    def capture(self):
        import omni.replicator.core as rep
        if not self.products:
            for semantic, path in self.session.config["camera_prims"].items():
                size = tuple(self.session.camera_geometry[semantic]["resolution"])
                product = rep.create.render_product(path, size)
                rgb = rep.AnnotatorRegistry.get_annotator("rgb")
                depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
                rgb.attach([product]); depth.attach([product])
                self.products[semantic] = product
                self.annotators[semantic] = (rgb, depth)
        rep.orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=False)
        result = {"rgb": {}, "depth_m": {}, "camera_prim": {},
                  "depth_convention": "camera_plane_distance_m"}
        for semantic, (rgb_ann, depth_ann) in self.annotators.items():
            rgb = np.asarray(rgb_ann.get_data())
            raw_depth = depth_ann.get_data()
            depth = np.asarray(raw_depth["data"] if isinstance(raw_depth, dict) else raw_depth)
            if depth.ndim == 3 and depth.shape[-1] == 1:
                depth = depth[..., 0]
            if rgb.ndim != 3 or rgb.shape[-1] < 3 or depth.ndim != 2:
                raise RuntimeError(f"invalid camera buffers for {semantic}: {rgb.shape}, {depth.shape}")
            if self.session.camera_calibration is not None:
                view = {"front_rgb": "front", "left_rgb": "left", "right_rgb": "right"}[semantic]
                if view not in self.warp_maps:
                    calibration = self.session.camera_calibration
                    self.warp_maps[view] = camera_warp_maps(
                        calibration["cameras"][view], camera_reference_intrinsics(calibration, view),
                        render_K=self.session.camera_geometry[semantic]["K"])
                import cv2
                rgb = cv2.remap(rgb, *self.warp_maps[view], interpolation=cv2.INTER_LINEAR)
                depth = cv2.remap(depth.astype(np.float32), *self.warp_maps[view],
                                  interpolation=cv2.INTER_NEAREST)
            result["rgb"][semantic] = np.asarray(rgb[..., :3], dtype=np.uint8).copy()
            result["depth_m"][semantic] = np.asarray(depth, dtype=np.float32).copy()
            result["camera_prim"][semantic] = self.session.config["camera_prims"][semantic]
        result["simulation_time_s"] = float(self.session.world.current_time)
        return result

    def close(self):
        self.products.clear()
        self.annotators.clear()
