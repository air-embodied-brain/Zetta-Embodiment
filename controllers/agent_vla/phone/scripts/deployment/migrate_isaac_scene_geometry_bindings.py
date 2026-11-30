#!/usr/bin/env python3
"""Add explicit task-object and wrist bindings to an older prepared scene."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from parameterize_native_scene import read, reseal, write


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def migrate(root: Path, object_id: str) -> dict:
    root = root.resolve(strict=True)
    bundle = root / "episode_000000"
    manifest_path = bundle / "isaacsim.json"
    manifest = read(manifest_path)
    before = digest(manifest_path)
    target = manifest["target_prim"]

    interface_path = bundle / "parameterization.json"
    if interface_path.is_file():
        interface = read(interface_path)
        relevant = interface["task_relevant_objects"]
        if object_id not in relevant:
            raise ValueError(f"{root}: {object_id!r} is not task relevant")
        primary = interface["objects"][object_id]["prim_paths"][0]
        if primary != target:
            raise ValueError(f"{root}: task primary {primary} != target_prim {target}")

    right_camera = manifest["camera_prims"]["right_rgb"]
    wrist = str(Path(right_camera).parent)
    if wrist in (".", "/") or not wrist.startswith("/"):
        raise ValueError(f"{root}: right camera has no absolute wrist parent")

    expected_objects = {object_id: target}
    for key, expected in (("task_object_prims", expected_objects),
                          ("gripper_reference_prim", wrist)):
        existing = manifest.get(key)
        if existing is not None and existing != expected:
            raise ValueError(f"{root}: existing {key} conflicts with migration")
        manifest[key] = expected
    write(manifest_path, manifest)

    record = {
        "schema_version": "arx.isaac_scene_geometry_bindings_migration.v1",
        "reason": "older prepared bundle predates explicit geometry binding contract",
        "isaacsim_sha256_before": before,
        "task_object_prims": expected_objects,
        "gripper_reference_prim": wrist,
    }
    record["isaacsim_sha256_after"] = digest(manifest_path)
    write(root / "isaac_scene_geometry_bindings_migration.json", record)
    reseal(root)
    ready_path = root / "READY.json"
    if ready_path.is_file():
        ready = read(ready_path)
        ready["execution_lock_sha256"] = digest(root / "execution.lock.json")
        write(ready_path, ready)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, action="append", required=True)
    parser.add_argument("--object-id", required=True)
    args = parser.parse_args()
    reports = {str(root): migrate(root, args.object_id) for root in args.root}
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
