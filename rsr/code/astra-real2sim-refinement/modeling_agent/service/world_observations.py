"""Evaluate frozen world observations against solver-produced states."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import mujoco
from .bundle import read, sha
from ..refinement.world_loss import motion_loss

def validate_world_store(directory, episode_ids):
    directory = Path(directory)
    manifest = read(directory / "manifest.json")
    if manifest.get("kind") not in {"sparse_multiview_label_centroid_trajectory"}:
        raise ValueError("Unsupported world observation schema")
    expected = {f"episode_{e:06d}.npz" for e in episode_ids}
    if not expected <= set(manifest["files"]):
        raise ValueError("World observations lack requested episodes")
    for name in expected:
        if sha(directory / name) != manifest["files"][name]:
            raise ValueError("World observations changed after reconstruction")
    return manifest

def evaluate_world_episode(env, physics_file, observation_file):
    with np.load(observation_file) as obs:
        real = obs["xyz"].copy(); valid = obs["valid"].copy()
        names = obs["geom_names"].tolist(); real_times = obs["time_s"].copy()
        uncertainty = float(obs["uncertainty_m"])
    with np.load(physics_file) as sim:
        states = sim["qpos"].copy(); times = sim["time_s"].copy()
    if len(real) != len(states) or not np.allclose(real_times, times, atol=2e-5):
        raise ValueError("World observation and simulation clocks differ")
    gids = [env.model.geom(name).id for name in names]
    xyz = np.empty_like(real)
    for i, state in enumerate(states):
        env.data.qpos[:] = state
        mujoco.mj_forward(env.model, env.data)
        xyz[i] = env.data.geom_xpos[gids]
    metrics = {name: motion_loss(real[:, k], xyz[:, k], valid=valid[:, k],
                                uncertainty_m=uncertainty)
               for k, name in enumerate(names)}
    usable = [x["loss"] for x in metrics.values() if x["available"]]
    return {"available": bool(usable), "loss": float(np.mean(usable)) if usable else None,
            "objects": metrics, "kind": "sparse_world_label_motion",
            "dense_pointcloud": False, "uncertainty_m": uncertainty}
