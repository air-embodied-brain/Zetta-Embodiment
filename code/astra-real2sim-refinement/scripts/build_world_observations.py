"""Reconstruct sparse world label trajectories with recorded robot FK and frozen cameras."""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import numpy as np
import mujoco
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modeling_agent.refinement.data import read_episodes
from modeling_agent.refinement.triangulation import triangulate
from modeling_agent.service.bundle import write, sha, robot_contract
VIEWS = ("front", "left", "right")
GEOMS = ("v_pink_external_band", "v_green_external_band", "v_blue_external_band")

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--observations", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    for p in (args.bundle, args.dataset, args.observations, args.output):
        if not p.resolve().is_relative_to(ROOT):
            raise ValueError("All inputs/outputs must be staged inside the repository")
    args.output.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("world_observer_env", args.bundle / "bench_env.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    env = module.PickUpTestTubeEnv(root=args.bundle, image_observations=False)
    cfg = json.loads((args.bundle / "runtime_config.json").read_text())
    report = []
    try:
        for episode in read_episodes(args.dataset, cfg["episode_ids"]):
            eid = episode["index"]; env.reset(options={"episode_id": eid})
            initial = env.data.geom_xpos[[env.model.geom(g).id for g in GEOMS]].copy()
            observations = {}
            for view in VIEWS:
                with np.load(args.observations / f"episode_{eid:06d}/{view}.npz") as z:
                    masks = np.unpackbits(z["packed_masks"], axis=-1)[..., :320]
                    valid = z["valid"][:, :3].copy()
                centers = np.full((episode["length"], 3, 2), np.nan)
                for i in range(episode["length"]):
                    for k in range(3):
                        ys, xs = np.nonzero(masks[i, k])
                        if valid[i, k] and len(xs) >= 5:
                            centers[i, k] = [xs.mean(), ys.mean()]
                        else:
                            valid[i, k] = False
                observations[view] = (centers, valid)
            xyz = np.full((episode["length"], 3, 3), np.nan)
            valid_world = np.zeros((episode["length"], 3), bool)
            errors = np.full((episode["length"], 3), np.nan)
            for i, state in enumerate(episode["state"]):
                # Observation-side FK only. No reference object state is fed into a replay.
                env.data.qpos[env.qadr[:6]] = state[7:13]
                env.data.qpos[env.qadr[6:]] = -np.clip(state[13], -3.4, 0) * .044 / 3.4
                mujoco.mj_forward(env.model, env.data)
                for k in range(3):
                    rays = []
                    for view in VIEWS:
                        centers, valid = observations[view]
                        if not valid[i, k]:
                            continue
                        cid = env.model.camera(view + "_cam").id
                        rays.append({"pixel": centers[i, k], "position": env.data.cam_xpos[cid],
                                     "rotation": env.data.cam_xmat[cid].reshape(3, 3),
                                     "fovy": env.model.cam_fovy[cid]})
                    point = triangulate(rays)
                    if point["valid"]:
                        xyz[i, k] = point["point"]; valid_world[i, k] = True
                        errors[i, k] = np.mean([point["reprojection_px"][j] for j in point["inliers"]])
            # Calibration plausibility is audited, not fitted to make simulation match.
            initial_error = np.linalg.norm(xyz[0] - initial, axis=-1)
            approved = valid_world[0] & (valid_world.mean(0) >= .25) & (initial_error <= .04)
            valid_world[:, ~approved] = False
            np.savez_compressed(args.output / f"episode_{eid:06d}.npz", xyz=xyz, valid=valid_world,
                                time_s=episode["time"], reprojection_px=errors,
                                geom_names=np.array(GEOMS), uncertainty_m=np.array(.015))
            record = {"episode": eid, "coverage": valid_world.mean(0).tolist(),
                      "initial_error_m": [float(x) if np.isfinite(x) else None for x in initial_error],
                      "approved": approved.tolist(), "frames": episode["length"]}
            report.append(record); print(json.dumps(record), flush=True)
    finally:
        env.close()
    write(args.output / "manifest.json", {
        "schema_version": 1, "kind": "sparse_multiview_label_centroid_trajectory",
        "dense_4d_reconstruction": False, "metric_units": "metres",
        "world_alignment": "fixed calibrated camera rig; no per-frame ICP",
        "robot_contract": robot_contract(args.bundle),
        "uncertainty_m": .015, "max_reprojection_px": 3., "minimum_ray_angle_deg": 5.,
        "limitation": "Label silhouette centers differ across views; camera calibration is inherited, not independently measured.",
        "episodes": report,
        "files": {p.name: sha(p) for p in args.output.glob("episode_*.npz")}})
if __name__ == "__main__":
    main()
