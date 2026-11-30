"""Reconcile the filesystem head with SQLite after an interrupted promotion."""
from pathlib import Path
from .bundle import read, write, inventory

def reconcile_promotion(store, project_id, directory):
    directory = Path(directory)
    pending = directory / "promotion_pending.json"
    if not pending.exists():
        return
    item = read(pending)
    revision = store.project(project_id)["revision"]
    if revision == item["head"]["revision"]:
        write(directory / "head.json", item["head"])
        write(directory / "scene_parameters.json", inventory(item["head"]["bundle"]))
    elif revision != item["before"]:
        raise RuntimeError("Promotion journal conflicts with the durable database revision")
    pending.unlink()
