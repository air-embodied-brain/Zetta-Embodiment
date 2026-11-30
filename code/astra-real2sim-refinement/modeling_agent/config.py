from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

PACKAGE = Path(__file__).parent
DEFAULT_FILES = [
    "scene.blend", "readme.md", "frame_map.csv", "verification.json",
    *[f"{kind}/{view}.mp4" for kind in ("real_rgb", "sim_rgb")
      for view in ("front", "left", "right")],
]
DEFAULT_CHECKS = ["video_alignment", "visual_review", "physics"]


class ConfigError(ValueError):
    pass


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def object_fields(value: Any, allowed: set[str], label: str) -> dict:
    if not isinstance(value, dict):
        raise ConfigError(f"{label} must be an object")
    unknown = set(value) - allowed
    if unknown:
        raise ConfigError(f"Unknown {label} fields: {', '.join(sorted(unknown))}")
    return value


def number(value: Any, label: str, minimum: float, *, integer: bool = False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < minimum
            or (integer and not isinstance(value, int))):
        raise ConfigError(f"{label} must be {'an integer' if integer else 'a number'} >= {minimum}")
    return value


def strings(value: Any, label: str, *, empty: bool = False) -> list[str]:
    if (not isinstance(value, list) or (not value and not empty)
            or any(not isinstance(x, str) or not x.strip() for x in value)):
        raise ConfigError(f"{label} must be a list of non-empty strings")
    return value


def text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{label} must be a non-empty string")
    return value


def relative_artifact(value: str) -> str:
    path = Path(value)
    windows = PureWindowsPath(value)
    if (path.is_absolute() or windows.drive or "\\" in value
            or any(part in {"..", "."} for part in value.split("/"))
            or ":" in value or value.endswith("/") or "//" in value):
        raise ConfigError(f"Artifact must be a relative file path using '/': {value}")
    return value


def resolve_path(value: str, base: Path) -> Path:
    path = Path(text(value, "path")).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


@dataclass(frozen=True)
class Task:
    id: str
    input_dir: Path
    episode: int
    instruction: str

    def as_dict(self) -> dict:
        return {**self.__dict__, "input_dir": str(self.input_dir)}


@dataclass(frozen=True)
class Config:
    source: Path
    run_root: Path
    executor: dict
    policy: dict
    acceptance: dict
    tasks: tuple[Task, ...]
    prompt: str
    shared_context: str

    def manifest(self) -> dict:
        return {
            "schema_version": 1, "run_root": str(self.run_root),
            "executor": self.executor, "policy": self.policy,
            "acceptance": self.acceptance,
            "tasks": [task.as_dict() for task in self.tasks],
            "prompt": self.prompt, "shared_context": self.shared_context,
            "result_schema": read_json(PACKAGE / "schemas" / "result.json"),
        }


def load_config(path: str | Path) -> Config:
    source = Path(path).resolve()
    raw = object_fields(read_json(source), {
        "schema_version", "run_root", "executor", "policy", "acceptance",
        "tasks", "prompt_file", "shared_context",
    }, "config")
    if raw.get("schema_version") != 1:
        raise ConfigError("schema_version must be 1")
    base = source.parent
    run_root = resolve_path(raw.get("run_root", "../runs/modeling"), base)
    executor = {
        "kind": "codex", "command": ["codex"], "model": None,
        "reasoning_effort": None, "sandbox": "workspace-write",
        "timeout_seconds": 21600, "heartbeat_seconds": 30,
        **object_fields(raw.get("executor", {}), {
            "kind", "command", "model", "reasoning_effort", "sandbox",
            "timeout_seconds", "heartbeat_seconds",
        }, "executor"),
    }
    if executor["kind"] not in {"codex", "mock"}:
        raise ConfigError("executor.kind must be codex or mock")
    strings(executor["command"], "executor.command")
    if executor["sandbox"] not in {"workspace-write", "read-only", "danger-full-access"}:
        raise ConfigError("Unsupported sandbox")
    for field in ("model", "reasoning_effort"):
        if executor[field] is not None:
            text(executor[field], f"executor.{field}")
    number(executor["timeout_seconds"], "timeout_seconds", 0.1)
    number(executor["heartbeat_seconds"], "heartbeat_seconds", 0.1)
    policy = {
        "max_attempts": 3, "retry_delay_seconds": 5, "stop_on_failure": False,
        **object_fields(raw.get("policy", {}), {
            "max_attempts", "retry_delay_seconds", "stop_on_failure",
        }, "policy"),
    }
    number(policy["max_attempts"], "max_attempts", 1, integer=True)
    number(policy["retry_delay_seconds"], "retry_delay_seconds", 0)
    if type(policy["stop_on_failure"]) is not bool:
        raise ConfigError("stop_on_failure must be boolean")
    acceptance = {
        "required_files": DEFAULT_FILES, "required_checks": DEFAULT_CHECKS,
        "validator_command": [], "validator_timeout_seconds": 300,
        **object_fields(raw.get("acceptance", {}), {
            "required_files", "required_checks", "validator_command",
            "validator_timeout_seconds",
        }, "acceptance"),
    }
    for name in ("required_files", "required_checks", "validator_command"):
        strings(acceptance[name], name, empty=name != "required_files")
    for name in ("required_files", "required_checks"):
        if len(set(acceptance[name])) != len(acceptance[name]):
            raise ConfigError(f"Duplicate values in {name}")
    for item in acceptance["required_files"]:
        relative_artifact(item)
    number(acceptance["validator_timeout_seconds"], "validator_timeout_seconds", 0.1)
    task_rows = raw.get("tasks")
    if not isinstance(task_rows, list) or not task_rows:
        raise ConfigError("tasks must be a non-empty ordered list")
    tasks = []
    seen = set()
    for row in task_rows:
        row = object_fields(row, {"id", "input_dir", "episode", "instruction"}, "task")
        task_id = text(row.get("id"), "task.id")
        if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", task_id)
                or task_id.lower() in seen
                or task_id.upper() in {"CON", "PRN", "AUX", "NUL", *[f"{x}{i}" for x in ("COM", "LPT") for i in range(1, 10)]}):
            raise ConfigError(f"Invalid or duplicate task id: {task_id}")
        seen.add(task_id.lower())
        input_dir = resolve_path(row.get("input_dir"), base)
        if input_dir == run_root or input_dir.is_relative_to(run_root) or run_root.is_relative_to(input_dir):
            raise ConfigError("input_dir and run_root must not contain each other")
        episode = number(row.get("episode", 0), "episode", 0, integer=True)
        instruction = row.get("instruction", "Reconstruct and physically replay this robot episode in Blender.")
        tasks.append(Task(task_id, input_dir, episode, text(instruction, "instruction")))
    prompt = (resolve_path(raw["prompt_file"], base).read_text(encoding="utf-8-sig")
              if "prompt_file" in raw else (PACKAGE / "prompts" / "modeling.md").read_text(encoding="utf-8"))
    shared_context = raw.get("shared_context", "")
    if not isinstance(shared_context, str):
        raise ConfigError("shared_context must be a string")
    return Config(source, run_root, executor, policy, acceptance, tuple(tasks), prompt, shared_context)
