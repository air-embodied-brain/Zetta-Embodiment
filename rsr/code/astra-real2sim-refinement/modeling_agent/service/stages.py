"""Durable, allowlisted fit stages sharing the API worker's project lock."""
from __future__ import annotations
from importlib import import_module
from pathlib import Path
from .bundle import read, write, sha

STAGES = {
    "lighting": "scripts.fit_scene_lighting",
    "surface_albedo": "scripts.fit_surface_albedo",
    "label_geometry": "scripts.fit_label_bands",
    "render_quality": "scripts.search_render_quality",
    "static_background": "scripts.search_static_background",
}

def run_stages(store, project_id, job_id, job_root, names):
    if len(names) != len(set(names)) or any(name not in STAGES for name in names):
        raise ValueError("Unknown or repeated fitting stage")
    job_root = Path(job_root).resolve()
    project_root = (store.root / "projects" / project_id).resolve()
    if not job_root.is_relative_to(project_root / "jobs"):
        raise ValueError("Fitting output must belong to the current project job")
    for index, name in enumerate(names):
        output = job_root / "stages" / f"{index:02d}_{name}"
        result_path = output / "result.json"
        marker = output / "completed.json"
        if marker.exists():
            record = read(marker)
            if not result_path.exists() or sha(result_path) != record["result_sha256"]:
                raise ValueError("Completed fitting-stage evidence changed")
            continue
        output.mkdir(parents=True, exist_ok=True)
        before = store.project(project_id)["revision"]
        store.event(project_id, job_id, "fitting_stage_started", {"stage": name, "base_revision": before})
        handler = import_module(STAGES[name]).run
        handler(project_id, store.root, output, lock_held=True, job_id=job_id)
        result = read(result_path)
        if result.get("status") not in ("promoted", "no_promotion"):
            raise ValueError("Fitting stage did not record a terminal gate disposition")
        after = store.project(project_id)["revision"]
        if result["status"] == "promoted":
            if not result.get("gate", {}).get("passed") or result.get("head", {}).get("revision") != after:
                raise ValueError("Fitting promotion is missing a matching passed gate")
        elif after != before:
            raise ValueError("Rejected fitting stage changed the accepted revision")
        record = {"stage": name, "before": before, "after": after,
                  "status": result["status"], "result_sha256": sha(result_path)}
        write(marker, record)
        store.event(project_id, job_id, "fitting_stage_completed", record)
