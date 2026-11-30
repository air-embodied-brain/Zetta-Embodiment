#!/usr/bin/env python3
"""Build board-local ink variants and score terminal state outside the controller."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def variant(source, target, dy_pixels, dz_pixels):
    from render_inkfit_rtx import Ink

    with np.load(source / "initial_ink.npz", allow_pickle=False) as archive:
        initial = {key: archive[key] for key in archive.files}
    alpha = initial["alpha"]
    rows, cols = np.nonzero(alpha)
    if not len(rows) or alpha.ndim != 2 or alpha.shape[0] != alpha.shape[1]:
        raise ValueError("Expected a nonempty square board-local ink mask")
    dy, dz = dy_pixels, dz_pixels
    if dy == 0 and dz == 0:
        raise ValueError("A randomized attempt must have a nonzero offset")
    new_rows, new_cols = rows + dz, cols + dy
    if (min(new_rows) < 0 or max(new_rows) >= alpha.shape[0]
            or min(new_cols) < 0 or max(new_cols) >= alpha.shape[1]):
        raise ValueError("Ink translation would clip the mask")
    shifted = np.zeros_like(alpha)
    shifted[new_rows, new_cols] = alpha[rows, cols]
    np.testing.assert_array_equal(shifted[new_rows, new_cols], alpha[rows, cols])
    assert np.count_nonzero(alpha) == np.count_nonzero(shifted)

    manifest = read(source / "isaacsim.json")
    stage_name = manifest["stage"]
    assert stage_name == "rax_ink_scene.usd"
    target.mkdir()
    for file in source.iterdir():
        if file.is_file() and (file.suffix != ".usd" or file.name == stage_name) and file.name != "initial_ink.npz":
            shutil.copy2(file, target / file.name)
    np.savez_compressed(target / "initial_ink.npz", **dict(initial, alpha=shifted))
    stage = Usd.Stage.Open(str(target / stage_name))
    stage.SetEditTarget(stage.GetRootLayer())
    ink = object.__new__(Ink)
    ink.alpha, ink.n, ink.Gf = shifted, alpha.shape[0], Gf
    ink.width, ink.height, ink.z0 = (float(initial[key]) for key in ("width", "height", "z0"))
    ink.mesh = UsdGeom.Mesh.Get(stage, "/Task/Whiteboard/ContactInk")
    ink.subsets = [UsdGeom.Subset.Get(stage, f"{ink.mesh.GetPath()}/Opacity{i}") for i in range(3)]
    ink.flush()
    if not stage.GetRootLayer().Save():
        raise RuntimeError("Could not save the shifted ink mesh")

    loaded = Usd.Stage.Open(str(target / stage_name))
    mesh = UsdGeom.Mesh.Get(loaded, "/Task/Whiteboard/ContactInk")
    points = np.asarray(mesh.GetPointsAttr().Get())
    rr, cc = np.nonzero(shifted >= 30)
    assert points.shape == (4*len(rr), 3) and len(rr)
    np.testing.assert_allclose(points[::4, 1], (cc/ink.n-.5)*ink.width, rtol=0, atol=1e-7)
    np.testing.assert_allclose(points[::4, 2], ink.z0+rr/ink.n*ink.height, rtol=0, atol=1e-7)
    for i, subset in enumerate(ink.subsets, 1):
        expected = np.flatnonzero(np.digitize(shifted[rr, cc], [30, 75, 145]) == i)
        stored = UsdGeom.Subset.Get(loaded, subset.GetPath()).GetIndicesAttr().Get()
        np.testing.assert_array_equal(stored, expected)
    record = {
        "source_episode": str(source),
        "board_translation_pixels_yz": [dy, dz],
        "board_translation_m_yz": [dy*ink.width/ink.n, dz*ink.height/ink.n],
        "ink_alpha_mass": int(shifted.sum()),
        "rendered_ink_cells": len(rr),
    }
    write(target / "ink_parameterization.json", record)
    return record


def score(episode, runtime, artifacts):
    from scipy.spatial.transform import Rotation

    trial = read(runtime / "trial-result.json")
    snapshot = read(runtime / "last-end-scene.json")
    evaluation = trial["evaluation"]
    live = read(artifacts / "live_wipe_metrics.json")
    if snapshot["evaluation"] != evaluation or live != evaluation:
        raise ValueError("Terminal and live wipe evaluations differ")
    with np.load(episode / "initial_ink.npz", allow_pickle=False) as archive:
        board, initial = archive["board"], archive["alpha"]
    with np.load(artifacts / "live_wipe_contact.npz", allow_pickle=False) as evidence:
        erased = 1.0 - float(evidence["alpha"].sum()) / float(initial.sum())
        contacts = int(len(evidence["points"]))
    np.testing.assert_allclose(erased, evaluation["erased_fraction"], rtol=0, atol=1e-9)
    assert contacts == evaluation["contact_kt"]

    stage = Usd.Stage.Open(str(episode / read(episode / "isaacsim.json")["stage"]))
    prim = stage.GetPrimAtPath("/Task/SpongeEraser")
    cache = UsdGeom.XformCache()
    inv = np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(prim)).T)
    points = []
    for child in Usd.PrimRange(prim):
        if child.IsA(UsdGeom.Mesh) and child.HasAPI(UsdPhysics.CollisionAPI):
            local = np.asarray(UsdGeom.Mesh(child).GetPointsAttr().Get())
            transform = inv @ np.asarray(cache.GetLocalToWorldTransform(child)).T
            points.extend(local @ transform[:3, :3].T + transform[:3, 3])
    if not points:
        raise ValueError("Missing sponge collision geometry")
    pose = snapshot["rigid"]["/Task/SpongeEraser"]
    world = Rotation.from_quat(pose["quaternion_wxyz"], scalar_first=True).apply(points) + pose["position_m"]
    clearance = float(np.min((world-board[:3, 3]) @ board[:3, 0]))
    return {
        "evaluation": evaluation, "contact_hull_clearance_m": clearance,
        "independent_pass": bool(evaluation["success"] and clearance > .010),
        "end_scene": str(runtime / "last-end-scene.json"),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="mode", required=True)
    make = commands.add_parser("variant")
    make.add_argument("source", type=Path)
    make.add_argument("output", type=Path)
    make.add_argument("dy_pixels", type=int)
    make.add_argument("dz_pixels", type=int)
    check = commands.add_parser("score")
    check.add_argument("episode", type=Path)
    check.add_argument("runtime", type=Path)
    check.add_argument("artifacts", type=Path)
    args = cli.parse_args()
    if args.mode == "variant":
        result = variant(args.source, args.output, args.dy_pixels, args.dz_pixels)
    else:
        result = score(args.episode, args.runtime, args.artifacts)
    print(json.dumps(result, allow_nan=False))

