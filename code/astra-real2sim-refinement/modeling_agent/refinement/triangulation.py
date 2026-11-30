"""Calibrated multiview label observations; these are sparse anchors, not dense 4D geometry."""
from __future__ import annotations
from itertools import combinations
import numpy as np

def project_point(point, position, rotation, fovy, width=320, height=240):
    local = (np.asarray(point) - position) @ rotation
    depth = -local[2]
    focal = .5 * height / np.tan(np.deg2rad(fovy) / 2)
    return np.array([width / 2 + focal * local[0] / depth,
                     height / 2 - focal * local[1] / depth]), depth

def triangulate(observations, *, width=320, height=240, max_reprojection_px=3.,
                min_angle_deg=5., max_ray_distance_m=.015):
    """Use only observed pixels and immutable calibrated camera extrinsics."""
    if len(observations) < 2:
        return {"valid": False, "reason": "fewer_than_two_views"}
    rays = []
    for obs in observations:
        u, v = obs["pixel"]
        focal = .5 * height / np.tan(np.deg2rad(obs["fovy"]) / 2)
        local = np.array([(u - width / 2) / focal, -(v - height / 2) / focal, -1.])
        direction = np.asarray(obs["rotation"]) @ local
        rays.append((np.asarray(obs["position"]), direction / np.linalg.norm(direction)))
    best = None
    for i, j in combinations(range(len(rays)), 2):
        origins = np.array([rays[k][0] for k in (i, j)])
        directions = np.array([rays[k][1] for k in (i, j)])
        angle = np.rad2deg(np.arccos(np.clip(abs(directions[0] @ directions[1]), 0, 1)))
        if angle < min_angle_deg:
            continue
        projectors = np.eye(3)[None] - directions[:, :, None] * directions[:, None, :]
        point = np.linalg.solve(projectors.sum(0), np.einsum("nij,nj->i", projectors, origins))
        errors, depths = [], []
        for obs in observations:
            pixel, depth = project_point(point, np.asarray(obs["position"]), np.asarray(obs["rotation"]),
                                         obs["fovy"], width, height)
            errors.append(float(np.linalg.norm(pixel - obs["pixel"])))
            depths.append(depth)
        inliers = [k for k, (e, d) in enumerate(zip(errors, depths)) if e <= max_reprojection_px and d > .02]
        if i not in inliers or j not in inliers:
            continue
        ray_distance = max(np.linalg.norm(np.cross(point - rays[k][0], rays[k][1])) for k in inliers)
        if ray_distance > max_ray_distance_m:
            continue
        quality = (-len(inliers), np.mean([errors[k] for k in inliers]))
        if best is None or quality < best[0]:
            best = (quality, {"valid": True, "point": point.tolist(), "inliers": inliers,
                             "reprojection_px": errors, "ray_distance_m": float(ray_distance),
                             "angle_deg": float(angle)})
    return best[1] if best else {"valid": False, "reason": "inconsistent_or_degenerate_views"}
