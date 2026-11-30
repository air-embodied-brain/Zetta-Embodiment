"""Update PourWater task thresholds and refresh the prepared scene seals."""
from pathlib import Path
import argparse
import json
import yaml
from scripts.deployment.parameterize_native_scene import digest
from zetta.evolution.jsonio import atomic_write_json


def migrate(task):
    spec = yaml.safe_load(task.read_text())
    criterion = spec.get("success", spec.get("success_evaluation", {}))
    if criterion.get("evaluator") != "water_pour_progress_v1":
        return False
    params = criterion["parameters"]
    params.update(fluid_fraction_in_cup=.40, max_spilled_fraction=.05)
    params.setdefault("spill_support_prim", "/Supports/Table")
    params.setdefault("spill_height_tolerance_m", .012)
    params.setdefault("spill_dwell_seconds", .10)
    bundle = task.parent
    changed = [task]
    atomic_write_json(task, spec, overwrite=True)
    ep, bp = (bundle / file for file in ("pi05_execution.json", "pi05_backend.json"))
    if ep.is_file() and bp.is_file():
        execution, backend = (json.loads(x.read_text()) for x in (ep, bp))
        execution["task_sha256"] = digest(task)
        if "task.yaml" in execution.get("simulator_files_sha256", {}):
            execution["simulator_files_sha256"]["task.yaml"] = digest(task)
        atomic_write_json(ep, execution, overwrite=True)
        backend["execution_config_sha256"] = digest(ep)
        atomic_write_json(bp, backend, overwrite=True)
        changed += [ep, bp]
    sums = bundle / "SHA256SUMS"
    if sums.is_file():
        hashes = {file.name: digest(file) for file in changed}
        lines = [line.split("  ", 1) for line in sums.read_text().splitlines()]
        sums.write_text("".join(f"{hashes.pop(name, sha)}  {name}\n" for sha, name in lines)
                        + "".join(f"{sha}  {name}\n" for name, sha in hashes.items()))
        changed.append(sums)
    lock_path = bundle.parent / "execution.lock.json"
    if lock_path.is_file() and bundle.name == "episode_000000":
        lock = json.loads(lock_path.read_text())
        for file in changed:
            lock["files"][file.relative_to(bundle.parent).as_posix()] = digest(file)
        atomic_write_json(lock_path, lock, overwrite=True)
        for name in ("READY.json", "PARAMETERIZED.json"):
            marker = bundle.parent / name
            if marker.is_file():
                contents = json.loads(marker.read_text())
                if "execution_lock_sha256" in contents:
                    contents["execution_lock_sha256"] = digest(lock_path)
                    atomic_write_json(marker, contents, overwrite=True)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    tasks = {path.resolve() for root in args.roots for path in root.rglob("task.yaml")
             if "water_pour_progress_v1" in path.read_text()}
    print(sum(migrate(task) for task in sorted(tasks)), "PourWater configs updated")

