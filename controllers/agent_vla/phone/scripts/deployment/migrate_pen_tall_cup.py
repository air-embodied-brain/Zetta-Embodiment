"""Migrate prepared single-target PickUpPen bundles to tall-cup scoring."""
import argparse
import json
from pathlib import Path

import yaml

from scripts.deployment.parameterize_native_scene import digest, read
from zetta.evolution.jsonio import atomic_write_json


EVALUATOR = "pen_tall_cup_progress_v2"
GEOMETRY = {key: value for key, value in read(
    Path(__file__).resolve().parents[2] / "configs/arx/stage_learning/pickup_pen_heartbeat_v2.json"
)["task"].items() if key in {"cup_origin_m", "cup_half_xy_m", "cup_depth_m", "pen_half_length_m"}}


def migrate(bundle):
    task = bundle / "task.yaml"
    scene = read(bundle / "isaacsim.json")
    objects = scene.get("task_object_prims", scene.get("target_prims", {}))
    if "pen" not in objects or "pen_rack" not in objects or scene.get("target_prim", objects.get(scene.get("contact_target_id"))) != objects["pen"]:
        return False
    settings = yaml.safe_load(task.read_text())
    key = "success" if "success" in settings else "success_evaluation"
    if key not in settings:
        return False
    execution_path = bundle / "pi05_execution.json"
    backend_path = bundle / "pi05_backend.json"
    execution, backend = read(execution_path), read(backend_path)
    lock_path = bundle.parent / "execution.lock.json"
    lock = read(lock_path) if lock_path.exists() else None
    changed = [task, execution_path, backend_path]
    settings[key] = {"evaluator": EVALUATOR, "parameters": {
        **GEOMETRY, "pen_prim": objects["pen"], "rack_prim": objects["pen_rack"], "lift_height_m": .05}}
    if key == "success_evaluation":
        settings[key]["implementation"] = "robots.arx.pen_tall_cup_progress.PenTallCupProgress"
    if yaml.safe_load(task.read_text()) != settings:
        atomic_write_json(task, settings, overwrite=True)
    execution["task_sha256"] = digest(task)
    if "task.yaml" in execution.get("simulator_files_sha256", {}):
        execution["simulator_files_sha256"]["task.yaml"] = execution["task_sha256"]
    atomic_write_json(execution_path, execution, overwrite=True)
    backend["execution_config_sha256"] = digest(execution_path)
    atomic_write_json(backend_path, backend, overwrite=True)
    sums = bundle / "SHA256SUMS"
    if sums.is_file():
        updates = {file.relative_to(bundle).as_posix(): digest(file) for file in changed}
        lines = [line.split("  ", 1) for line in sums.read_text().splitlines()]
        sums.write_text("".join(f"{updates.pop(name, old)}  {name}\n" for old, name in lines)
                        + "".join(f"{value}  {name}\n" for name, value in updates.items()))
        changed.append(sums)
    if lock is not None:
        for file in changed:
            lock["files"][file.relative_to(bundle.parent).as_posix()] = digest(file)
        atomic_write_json(lock_path, lock, overwrite=True)
        lock_sha = digest(lock_path)
        for name in ("READY.json", "PARAMETERIZED.json"):
            marker_path = bundle.parent / name
            if marker_path.is_file():
                marker = read(marker_path)
                if "execution_lock_sha256" in marker:
                    marker["execution_lock_sha256"] = lock_sha
                    atomic_write_json(marker_path, marker, overwrite=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    bundles = sorted({path.parent.resolve() for root in args.roots
                      for path in root.rglob("isaacsim.json")
                      if (path.parent / "pi05_execution.json").is_file()
                      and (path.parent / "task.yaml").is_file()})
    migrated = [str(bundle) for bundle in bundles if migrate(bundle)]
    print(json.dumps({"migrated": len(migrated), "bundles": migrated}))


if __name__ == "__main__":
    main()

