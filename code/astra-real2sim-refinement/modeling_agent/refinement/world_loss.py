"""View-independent physical losses. Missing observations are never zero error."""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree

def task_loss(physics: dict, *, lift_m: float = .08, expected_success: bool = True) -> float:
    if lift_m <= 0:
        raise ValueError("Positive task lift threshold required")
    if not expected_success:
        raise ValueError("Failure demonstrations require explicit state targets, not a success label")
    success = bool(physics["success_proxy"])
    progress = np.clip(float(physics["max_lift_m"]) / lift_m, 0, 1)
    return float(.7 * (not success) + .3 * (1 - progress))

def fit_static_world(source, target, *, allow_scale=False):
    """One alignment from static calibration anchors; never align each moving object."""
    a, b = np.asarray(source, float), np.asarray(target, float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or len(a) < 3:
        raise ValueError("At least three corresponding 3D static anchors required")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite calibration anchors")
    ac, bc = a - a.mean(0), b - b.mean(0)
    if np.linalg.matrix_rank(ac) < 2 or np.linalg.matrix_rank(bc) < 2:
        raise ValueError("Collinear calibration anchors")
    u, s, vt = np.linalg.svd(ac.T @ bc)
    correction = np.eye(3)
    correction[-1, -1] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ correction @ vt
    scale = float(np.sum(s * np.diag(correction)) / np.sum(ac * ac)) if allow_scale else 1.
    translation = b.mean(0) - scale * a.mean(0) @ rotation
    residual = scale * a @ rotation + translation - b
    return {"rotation": rotation, "scale": scale, "translation": translation,
            "rmse_m": float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))}

def transform_world(points, alignment):
    return alignment["scale"] * np.asarray(points) @ alignment["rotation"] + alignment["translation"]

def cloud_distance(real, simulated, *, confidence=None, threshold=.7, trim=.95):
    """Symmetric trimmed Chamfer in metres, with no ICP or framewise registration."""
    a, b = np.asarray(real, float), np.asarray(simulated, float)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1:] != (3,) or b.shape[1:] != (3,):
        raise ValueError("Point clouds must have shape N x 3")
    valid = np.isfinite(a).all(axis=1)
    if confidence is not None:
        conf = np.asarray(confidence, float)
        if conf.shape != (len(a),):
            raise ValueError("Confidence must correspond to each real point")
        valid &= np.isfinite(conf) & (conf >= threshold)
    a, b = a[valid], b[np.isfinite(b).all(axis=1)]
    if len(a) < 8 or len(b) < 8:
        return {"available": False, "distance_m": None, "real_points": len(a), "sim_points": len(b)}
    if not 0 < trim <= 1:
        raise ValueError("trim must be in (0, 1]")
    distances = [cKDTree(b).query(a)[0], cKDTree(a).query(b)[0]]
    score = np.mean([np.sort(d)[:max(1, int(np.ceil(trim * len(d))))].mean() for d in distances])
    return {"available": True, "distance_m": float(score), "real_points": len(a), "sim_points": len(b)}

def motion_loss(real_xyz, sim_xyz, *, valid=None, uncertainty_m=.01, normalization_m=.08):
    """Compare world displacements after one fixed calibration, preserving action effects."""
    real, sim = np.asarray(real_xyz, float), np.asarray(sim_xyz, float)
    if real.shape != sim.shape or real.ndim != 2 or real.shape[1] != 3:
        raise ValueError("Aligned T x 3 trajectories required")
    ok = np.isfinite(real).all(1) & np.isfinite(sim).all(1)
    if valid is not None:
        ok &= np.asarray(valid, bool)
    if not ok[0] or np.count_nonzero(ok) < 3:
        return {"available": False, "loss": None, "coverage": float(ok.mean())}
    delta = (real - real[0]) - (sim - sim[0])
    error = np.linalg.norm(delta[ok], axis=1)
    loss = np.clip(np.maximum(error - uncertainty_m, 0) / normalization_m, 0, 1)
    return {"available": True, "loss": float(loss.mean()),
            "rmse_m": float(np.sqrt(np.mean(error ** 2))), "coverage": float(ok.mean())}

def combine_losses(visual: float, task: float, world: float | None = None):
    """Task dominates by default; unavailable 3D weight goes to observed image evidence."""
    values = [visual, task] + ([] if world is None else [world])
    if not np.isfinite(values).all() or min(values) < 0:
        raise ValueError("Finite nonnegative losses required")
    weights = {"task": .6, "world": .2 if world is not None else 0.,
               "visual": .2 if world is not None else .4}
    total = weights["task"] * task + weights["visual"] * visual
    if world is not None:
        total += weights["world"] * world
    return {"total": float(total), "task": task, "visual": visual,
            "world": world, "weights": weights, "world_available": world is not None}
