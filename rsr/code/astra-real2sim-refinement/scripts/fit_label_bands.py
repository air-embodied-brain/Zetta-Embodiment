"""Fit shared label-band axial offsets and extents from pre-contact real masks."""
from __future__ import annotations
import argparse, fcntl, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MUJOCO_GL", "egl")
import cv2
import mujoco
import numpy as np
from modeling_agent.service.bundle import read, write, inventory
from modeling_agent.service.store import Store
from modeling_agent.service.pickup_backend import PickupBackend
from modeling_agent.refinement.evaluation import render_view

def axial_warp(centre, axis_px_per_m, offset_m, height_scale):
    """Local affine projection proposal; exact renderer gates the approximation."""
    centre = np.asarray(centre, float)
    axis = np.asarray(axis_px_per_m, float)
    if centre.shape != (2,) or axis.shape != (2,) or not np.isfinite([*centre, *axis, offset_m, height_scale]).all():
        raise ValueError("Finite 2D centre/axis and scalar parameters required")
    if height_scale <= 0 or np.linalg.norm(axis) < 1e-8:
        raise ValueError("Positive extent and nondegenerate projected axis required")
    unit = axis / np.linalg.norm(axis)
    linear = np.eye(2) + (height_scale - 1) * np.outer(unit, unit)
    shift = centre - linear @ centre + offset_m * axis
    return np.c_[linear, shift].astype("float32")

def grid_fit(samples):
    if not samples:
        return {"offset_m": 0., "height_scale": 1., "samples": 0, "reason": "no qualified masks"}
    def score(offset, height):
        scores = []
        for sim, real, centre, axis in samples:
            warped = cv2.warpAffine(sim, axial_warp(centre, axis, offset, height),
                (real.shape[1], real.shape[0]), flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT).astype(bool)
            scores.append(float(np.count_nonzero(warped & real) / max(1, np.count_nonzero(warped | real))))
        return float(np.mean(scores))
    baseline = score(0., 1.)
    rows = []
    for z in np.linspace(-.025, .025, 21):
        for height in np.linspace(.5, 1.5, 11):
            rows.append({"offset_m": float(z), "height_scale": float(height), "mean_iou": score(z, height)})
    best = max(rows, key=lambda x: (x["mean_iou"], -abs(x["offset_m"]), -abs(x["height_scale"]-1)))
    return {**best, "baseline_iou": baseline, "samples": len(samples), "grid": rows}

def run(project_id, store_root=None, output_directory=None, *, lock_held=False, job_id=None):
    args = argparse.Namespace(project=project_id)
    store = Store(store_root or ROOT / "runs/api")
    project = store.project(project_id)
    directory = store.root / "projects" / project_id
    directory.mkdir(parents=True, exist_ok=True)
    lock = None
    if not lock_held:
        lock = (directory / "worker.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    backend = PickupBackend(project, directory)
    head = backend.initialize()
    source = Path(head["bundle"])
    out = Path(output_directory or directory / "label_search")
    out.mkdir(exist_ok=True)
    cache = backend.locked.solve(source, workers=8)
    env = backend.locked.env_class()(root=source, image_observations=False)
    renderer, option = backend.locked.renderer_for(env)
    colours = ("pink", "green", "blue")
    gids = [env.model.geom("v_" + c + "_external_band").id for c in colours]
    samples = {c: [] for c in colours}
    evidence = []
    try:
        for eid in project["spec"]["episode_ids"]:
            env.reset(options={"episode_id": eid})
            with np.load(cache / f"episode_{eid:06d}.npz") as z:
                qpos, qvel = z["qpos"], z["qvel"]
            real = {}
            for view in ("front", "left", "right"):
                with np.load(Path(project["spec"]["observations"]) / f"episode_{eid:06d}/{view}.npz") as z:
                    real[view] = (np.unpackbits(z["packed_masks"], axis=-1)[..., :320].astype(bool), z["valid"].copy())
            initial = {}
            for frame in np.unique(np.rint(np.array([0., .05, .1]) * (len(qpos)-1)).astype(int)):
                env.data.qpos[:] = qpos[frame]
                env.data.qvel[:] = qvel[frame]
                mujoco.mj_forward(env.model, env.data)
                for gid in gids:
                    if frame == 0:
                        initial[gid] = env.data.geom_xpos[gid].copy()
                for view, (masks, valid) in real.items():
                    _, sim_masks = render_view(renderer, option, env, view, [[gid] for gid in gids])
                    cid = env.model.camera(view + "_cam").id
                    rotation = env.data.cam_xmat[cid].reshape(3, 3)
                    camera_pos = env.data.cam_xpos[cid]
                    focal = 120 / np.tan(np.deg2rad(env.model.cam_fovy[cid]) / 2)
                    def project_point(point):
                        cam = (point-camera_pos) @ rotation
                        if -cam[2] <= .01:
                            return None
                        return np.array([160+focal*cam[0]/(-cam[2]), 120-focal*cam[1]/(-cam[2])])
                    for index, (colour, gid) in enumerate(zip(colours, gids)):
                        if not valid[frame, index] or np.linalg.norm(env.data.geom_xpos[gid]-initial[gid]) > .002:
                            continue
                        truth, sim = masks[frame, index], sim_masks[index]
                        if truth.sum() < 12 or sim.sum() < 12:
                            continue
                        bid = env.model.geom_bodyid[gid]
                        centre = project_point(env.data.geom_xpos[gid])
                        endpoint = project_point(env.data.geom_xpos[gid] + .001*env.data.xmat[bid].reshape(3,3)[:,2])
                        if centre is None or endpoint is None or np.linalg.norm(endpoint-centre) < .02:
                            continue
                        sim = cv2.resize(sim.astype("uint8"), (160,120), interpolation=cv2.INTER_NEAREST)
                        truth = cv2.resize(truth.astype("uint8"), (160,120), interpolation=cv2.INTER_NEAREST).astype(bool)
                        if truth.sum() < 3 or sim.sum() < 3:
                            continue
                        samples[colour].append((sim, truth, centre*.5, (endpoint-centre)*500))
                        evidence.append({"episode":eid, "frame":int(frame), "view":view, "colour":colour})
            print("LABEL_EVIDENCE", eid, {k:len(v) for k,v in samples.items()}, flush=True)
    finally:
        renderer.close()
        env.close()
    fits = {}
    for colour in colours:
        fits[colour] = grid_fit(samples[colour])
        print("LABEL_FIT", colour, {k:v for k,v in fits[colour].items() if k != "grid"}, flush=True)
    write(out/"fit.json", {"fits":fits, "evidence":evidence,
        "scope":"Shared band geometry; three early frames/episode, object displacement <=2 mm",
        "approximation":"Projected affine masks only generate proposals; exact full-frame renderer and physical gate decide"})
    before_screen = backend.evaluate(source, out/"sampled_baseline", stride=30)
    rows = []
    for fraction in (.5, 1.):
        parameters = dict(head["parameters"])
        for colour, fit in fits.items():
            parameters[colour+"_label_z"] += fraction*fit["offset_m"]
            parameters[colour+"_label_height"] *= 1+fraction*(fit["height_scale"]-1)
        candidate = backend.candidate(parameters)
        score = backend.evaluate(candidate, out/f"sampled_{fraction}", stride=30)
        assert before_screen["physics_cache"] == score["physics_cache"]
        rows.append({"fraction":fraction, "parameters":parameters, "candidate":str(candidate),
                     "mean_loss":score["mean_loss"], "improvement":before_screen["mean_loss"]-score["mean_loss"]})
        write(out/"screening.json", {"candidates":rows})
    finalists = sorted([x for x in rows if x["improvement"] > .000005], key=lambda x:x["mean_loss"])
    if not finalists:
        write(out/"result.json", {"status":"no_promotion", "reason":"No exact sampled improvement"})
        return
    before = backend.evaluate(source, out/"baseline")
    passing, gates = [], []
    for row in finalists:
        path = out/f"full_{row['fraction']}"
        after = backend.evaluate(row["candidate"], path, video=True)
        assert before["physics_cache"] == after["physics_cache"]
        gate = backend.gate(before, after, min_improvement=.00002)
        write(path/"gate.json", gate)
        gates.append({"parameters":row["parameters"], "gate":gate})
        store.event(args.project, job_id, "label_geometry_gate", gates[-1])
        if gate["passed"]:
            passing.append((after["mean_loss"], row, gate, path, after))
    if not passing:
        write(out/"result.json", {"status":"no_promotion", "gates":gates})
        return
    _, row, gate, path, after = min(passing, key=lambda x:x[0])
    revision = backend.candidate_key(row["parameters"])
    new = {"revision":revision, "bundle":row["candidate"], "parameters":row["parameters"]}
    new.update({k:v for k,v in head.items() if k.startswith("parameter_anchor")})
    write(directory/"promotion_pending.json", {"before":head["revision"], "head":new})
    store.promote(args.project, job_id, head["revision"], revision, gate)
    write(directory/"head.json", new)
    (directory/"promotion_pending.json").unlink()
    write(directory/"scene_parameters.json", inventory(new["bundle"]))
    archive = backend.export(new, out/"scene_bundle", videos=path)
    write(out/"result.json", {"status":"promoted", "head":new, "gate":gate, "scene_zip":str(archive), "metrics":after})

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", required=True)
    ap.add_argument("--store", type=Path, default=ROOT / "runs/api")
    args = ap.parse_args()
    run(args.project, args.store)

if __name__ == "__main__":
    main()
