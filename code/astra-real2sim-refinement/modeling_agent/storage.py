from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from .config import Config, ConfigError, digest, read_json


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


class RunLock:
    """OS-owned lock: controller crashes do not leave a stale lock directory."""

    def __init__(self, root: Path):
        self.path = root / ".run.lock"
        self.stream = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+b")
        self.stream.seek(0, os.SEEK_END)
        if self.stream.tell() == 0:
            self.stream.write(b"0")
            self.stream.flush()
        self.stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.stream.close()
            raise ConfigError(f"Another scheduler is running in {self.path.parent}") from exc
        return self

    def __exit__(self, *_):
        self.stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream, fcntl.LOCK_UN)
        finally:
            self.stream.close()


class Store:
    def __init__(self, config: Config):
        self.config = config
        self.root = config.run_root
        self.state_path = self.root / "state.json"

    def initialize(self) -> dict:
        manifest = self.config.manifest()
        manifest_hash = digest(manifest)
        manifest_path = self.root / "manifest.json"
        self.root.mkdir(parents=True, exist_ok=True)
        if manifest_path.exists():
            if digest(read_json(manifest_path)) != manifest_hash:
                raise ConfigError("Run configuration changed. Use a new run_root; existing runs are immutable.")
        else:
            if self.state_path.exists():
                raise ConfigError("state.json exists without manifest.json; restore the manifest")
            atomic_json(manifest_path, manifest)
        if self.state_path.exists():
            state = read_json(self.state_path)
            if state.get("manifest_sha256") != manifest_hash:
                raise ConfigError("State/manifest mismatch")
            if list(state.get("tasks", {})) != [task.id for task in self.config.tasks]:
                raise ConfigError("State task order differs from manifest")
            return state
        state = {
            "schema_version": 1, "manifest_sha256": manifest_hash,
            "created_at": now(), "updated_at": now(), "status": "pending",
            "executor_kind": self.config.executor["kind"],
            "tasks": {task.id: {
                "status": "pending", "attempts": [], "message": "",
                "attempt_limit": self.config.policy["max_attempts"],
            } for task in self.config.tasks},
        }
        self.save(state)
        return state

    def save(self, state: dict) -> None:
        state["updated_at"] = now()
        atomic_json(self.state_path, state)

    def event(self, kind: str, **fields) -> None:
        with (self.root / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"time": now(), "type": kind, **fields}, ensure_ascii=False) + "\n")
            stream.flush()

    def summary(self, state: dict) -> None:
        rows = ["# Modeling Run", "", f"Status: {state['status']}",
                f"Executor: {state['executor_kind']}", "",
                "| Task | Status | Attempts | Message |", "|---|---|---:|---|"]
        for task_id, task in state["tasks"].items():
            message = task["message"].replace("\n", " ").replace("|", "\\|")
            rows.append(f"| {task_id} | {task['status']} | {len(task['attempts'])} | {message} |")
        rows += ["", "Acceptance details are stored in each attempt's validation.json.",
                 "Model-reported checks are not independent physics certification.", ""]
        (self.root / "summary.md").write_text("\n".join(rows), encoding="utf-8")
