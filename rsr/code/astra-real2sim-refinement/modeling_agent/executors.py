from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from .config import Config, Task
from .process import resolve_command, run_process
from .storage import atomic_json


@dataclass(frozen=True)
class Context:
    config: Config
    task: Task
    workspace: Path
    artifacts: Path
    attempt_dir: Path
    attempt_number: int
    previous_error: str


def build_prompt(ctx: Context) -> str:
    contract = {
        "task_id": ctx.task.id,
        "input_dir": str(ctx.task.input_dir),
        "episode": ctx.task.episode,
        "workspace": str(ctx.workspace),
        "artifact_dir": str(ctx.artifacts),
        "instruction": ctx.task.instruction,
        "attempt_number": ctx.attempt_number,
        "previous_error": ctx.previous_error,
        "required_artifacts": ctx.config.acceptance["required_files"],
        "required_checks": ctx.config.acceptance["required_checks"],
    }
    return (ctx.config.prompt + "\n\n## Shared Context\n" + ctx.config.shared_context
            + "\n\n## Current Task\n```json\n"
            + json.dumps(contract, indent=2, ensure_ascii=False) + "\n```\n")


class CodexExecutor:
    def command(self, ctx: Context) -> list[str]:
        settings = ctx.config.executor
        command = resolve_command(settings["command"])
        command += ["-a", "never", "exec", "--skip-git-repo-check", "--color", "never",
                    "--json", "--sandbox", settings["sandbox"], "--cd", str(ctx.workspace),
                    "--output-schema", str(ctx.attempt_dir / "result-schema.json"),
                    "--output-last-message", str(ctx.attempt_dir / "result.json")]
        if settings["model"]:
            command += ["--model", settings["model"]]
        if settings["reasoning_effort"]:
            command += ["-c", "model_reasoning_effort=" + json.dumps(settings["reasoning_effort"])]
        return [*command, "-"]

    def execute(self, ctx: Context, *, on_start, on_heartbeat) -> dict:
        from .doctor import provider_status

        command = self.command(ctx)
        atomic_json(ctx.attempt_dir / "command.json", {"argv": command})
        atomic_json(ctx.attempt_dir / "provider.json", provider_status())
        return run_process(
            command, cwd=ctx.workspace, stdin_path=ctx.attempt_dir / "prompt.md",
            stdout_path=ctx.attempt_dir / "codex.events.jsonl",
            stderr_path=ctx.attempt_dir / "stderr.log",
            timeout=ctx.config.executor["timeout_seconds"],
            heartbeat=ctx.config.executor["heartbeat_seconds"],
            on_start=on_start, on_heartbeat=on_heartbeat,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )


class MockExecutor:
    """Explicit offline harness demo; its outputs are never physical models."""

    def execute(self, ctx: Context, *, on_start, on_heartbeat) -> dict:
        for name in ctx.config.acceptance["required_files"]:
            path = ctx.artifacts / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"MOCK ONLY: {ctx.task.id}, attempt {ctx.attempt_number}\n", encoding="utf-8")
        atomic_json(ctx.attempt_dir / "result.json", {
            "task_id": ctx.task.id, "status": "completed", "summary": "Offline mock demonstration only",
            "artifacts": ctx.config.acceptance["required_files"],
            "checks": [{"name": name, "passed": True, "evidence": "MOCK ONLY: no modeling or physics was performed"}
                       for name in ctx.config.acceptance["required_checks"]],
            "limitations": ["Mock data is not a model, video, or physics result."],
        })
        atomic_json(ctx.attempt_dir / "command.json", {"executor": "mock"})
        return {"return_code": 0, "reason": None, "elapsed_seconds": 0}
