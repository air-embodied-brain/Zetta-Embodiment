"""Materialize frozen wipe layouts by moving the board and its ink together."""
import argparse
import hashlib
import json
from pathlib import Path
import socket

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

from scripts.deployment.parameterize_native_scene import prepare, reseal

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
SOURCE = REPO / "runs/pi05_multitask_v14_replay7_step1800/scene_index.json"
INTERFACE = ROOT / "parameterization.json"
BOARD = "/Task/Whiteboard"
ERASER = "/Task/SpongeEraser"
HOLDOUT = {"wipe--episode060", "wipe--episode064"}


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def geometry(bundle):
    config = json.loads((bundle / "isaacsim.json").read_text())
    stage = Usd.Stage.Open(str(bundle / config["stage"]))
    cache = UsdGeom.XformCache()
    board = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(BOARD))).T
    eraser = stage.GetPrimAtPath(ERASER)
    eraser_world = np.asarray(cache.GetLocalToWorldTransform(eraser)).T
    eraser_inverse = np.linalg.inv(eraser_world)
    hulls = []
    for prim in Usd.PrimRange(eraser):
        if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
            matrix = eraser_inverse @ np.asarray(cache.GetLocalToWorldTransform(prim)).T
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
            hulls.append(points @ matrix[:3, :3].T + matrix[:3, 3])
    if not hulls:
        raise ValueError("missing eraser collision hull")
    hull = np.concatenate(hulls)
    normal_gap = (hull @ eraser_world[:3, :3].T + eraser_world[:3, 3] - board[:3, 3]) @ board[:3, 0]
    return board, hull, float(normal_gap.min())


def sample_ports():
    with socket.socket() as first, socket.socket() as second:
        first.bind(("127.0.0.1", 0))
        second.bind(("127.0.0.1", 0))
        return first.getsockname()[1], second.getsockname()[1]


def prepare_layout(item):
    root, slot, source, seed = item
    rng = np.random.default_rng(seed)
    source_scene = Path(source["scene"])
    board, _, gap = geometry(source_scene)
    # Keep the initial hold fixed. Shift the board and the ink in the board's
    # two in-plane axes. Limited normal variation probes approach sensitivity.
    advance = min(.012, max(0., gap - .030))
    board_delta = np.array([rng.uniform(-.012, advance), rng.uniform(-.024, .024), 0.0])
    # Keep the frame on the floor by zeroing world vertical movement.
    shift = board[:3, :3] @ board_delta
    shift[2] = 0.
    name = f"L{slot:02}"
    output = root / "wipe" / name
    changes = {"whiteboard": {"translation_m": shift.tolist(), "rotation_deg": [0., 0., 0.]}}
    prepare(Path(source["trial"]).parent, output, changes, *sample_ports(), interface=INTERFACE)
    bundle = output / "episode_000000"
    with np.load(bundle / "initial_ink.npz", allow_pickle=False) as data:
        ink = {key: data[key] for key in data.files}
    board, hull, gap = geometry(bundle)
    ink["board"] = board
    if gap < .025:
        raise ValueError(f"{name}: insufficient authored board clearance, {gap:.4f} m")
    np.savez_compressed(bundle / "initial_ink.npz", **ink)
    # Separate seeds reproduce the same held reset and policy sampling in both arms.
    trial_path = output / "trial.json"
    trial = json.loads(trial_path.read_text())
    trial["environment"]["seed"] = int(seed)
    trial["vla"]["inference_seed"] = int(seed)
    write(trial_path, trial)
    model_profile = Path(source['trial']).parent / 'model_profile.json'
    (output / 'model_profile.json').write_bytes(model_profile.read_bytes())
    write(output / "reset_geometry.json", {"board_to_world": board.tolist(),
          "eraser_hull_local_m": hull.tolist(), "authored_panel_clearance_m": gap})
    reseal(output)
    (output / "PARAMETERIZED.json").unlink()
    lock = hashlib.sha256((output / "execution.lock.json").read_bytes()).hexdigest()
    write(output / "READY.json", {"status": "ready", "execution_lock_sha256": lock})
    return {"id": name, "layout_seed": int(seed), "source": source["id"], "trial": str(trial_path),
            "scene": str(bundle), "world_translation_m": shift.tolist(), "execution_lock_sha256": lock}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--round", type=int, required=True)
    args = p.parse_args()
    root = ROOT / f"round-{args.round:02d}"
    root.mkdir(exist_ok=False)
    sources = [row for row in json.loads(SOURCE.read_text())["tasks"]["wipe"] if row["id"] not in HOLDOUT]
    rng = np.random.default_rng(114201800 + args.round)
    ids = list(rng.permutation(len(sources))) + list(rng.permutation(len(sources)))
    jobs = [(root, slot, sources[i], int(rng.integers(1, 2**31 - 1))) for slot, i in enumerate(ids[:10], 1)]
    rows = [prepare_layout(job) for job in jobs]
    write(root / "layout_index.json", {"tasks": {"wipe": rows}})
    print(root, len(rows), flush=True)


if __name__ == "__main__":
    main()
