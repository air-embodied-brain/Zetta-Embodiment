from __future__ import annotations

import hashlib
import os
from pathlib import Path

from .config import ConfigError, read_json, relative_artifact
from .executors import Context
from .process import resolve_command, run_process
from .storage import atomic_json


def artifact_info(root: Path, name: str) -> dict:
    relative_artifact(name)
    path = root / name
    if not path.resolve().is_relative_to(root.resolve()):
        raise ConfigError(f"Artifact escapes output directory: {name}")
    if not path.is_file() or path.stat().st_size == 0:
        raise ConfigError(f"Missing or empty artifact: {name}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": name, "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def validate_result(ctx: Context, execution: dict, *, on_start=None, on_heartbeat=None) -> dict:
    report = {"accepted": False, "status": "failed", "errors": [], "artifacts": [],
              "model_reported_checks": [], "independent_validator": None,
              "executor_kind": ctx.config.executor["kind"]}
    errors = report["errors"]
    if execution["return_code"] != 0 or execution["reason"]:
        errors.append(f"Execution failed: exit={execution['return_code']}, reason={execution['reason']}")
        return report
    try:
        result = read_json(ctx.attempt_dir / "result.json")
        expected = {"task_id", "status", "summary", "artifacts", "checks", "limitations"}
        if not isinstance(result, dict) or set(result) != expected:
            raise ConfigError("Final result does not match the required object fields")
        if result["task_id"] != ctx.task.id:
            raise ConfigError("Final result task_id mismatch")
        if result["status"] not in {"completed", "failed", "blocked"}:
            raise ConfigError("Invalid result status")
        if not isinstance(result["summary"], str) or not result["summary"].strip():
            raise ConfigError("Result summary is empty")
        for name in ("artifacts", "limitations"):
            if not isinstance(result[name], list) or any(not isinstance(x, str) for x in result[name]):
                raise ConfigError(f"Invalid result {name}")
        if not isinstance(result["checks"], list):
            raise ConfigError("Result checks must be a list")
        checks = {}
        for check in result["checks"]:
            if (not isinstance(check, dict) or set(check) != {"name", "passed", "evidence"}
                    or not isinstance(check["name"], str) or not check["name"].strip()
                    or type(check["passed"]) is not bool
                    or not isinstance(check["evidence"], str) or not check["evidence"].strip()):
                raise ConfigError("Invalid check or missing evidence")
            if check["name"] in checks:
                raise ConfigError(f"Duplicate check: {check['name']}")
            checks[check["name"]] = check
        report["model_reported_checks"] = result["checks"]
        report["summary"] = result["summary"]
        report["limitations"] = result["limitations"]
        if result["status"] != "completed":
            report["status"] = result["status"]
            errors.append(result["summary"])
            return report
        if len(set(result["artifacts"])) != len(result["artifacts"]):
            raise ConfigError("Duplicate artifact paths")
        for name in ctx.config.acceptance["required_files"]:
            if name not in result["artifacts"]:
                errors.append(f"Required artifact not declared: {name}")
        for name in result["artifacts"]:
            report["artifacts"].append(artifact_info(ctx.artifacts, name))
        for name in ctx.config.acceptance["required_checks"]:
            if name not in checks or not checks[name]["passed"]:
                errors.append(f"Required check not passed: {name}")
        for check in checks.values():
            if not check["passed"]:
                errors.append(f"Reported failed check: {check['name']}")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        errors.append(f"Invalid result: {exc}")
    if errors:
        return report
    validator = ctx.config.acceptance["validator_command"]
    if validator:
        # Paths are environment values, never interpolated shell commands.
        environment = {
            **os.environ, "MODELING_TASK_ID": ctx.task.id,
            "MODELING_INPUT_DIR": str(ctx.task.input_dir),
            "MODELING_ARTIFACT_DIR": str(ctx.artifacts),
            "MODELING_RESULT_PATH": str(ctx.attempt_dir / "result.json"),
            "MODELING_EPISODE": str(ctx.task.episode),
        }
        command = resolve_command(validator)
        atomic_json(ctx.attempt_dir / "validator-command.json", {"argv": command})
        outcome = run_process(
            command, cwd=ctx.workspace, stdin_path=None,
            stdout_path=ctx.attempt_dir / "validator.stdout.log",
            stderr_path=ctx.attempt_dir / "validator.stderr.log",
            timeout=ctx.config.acceptance["validator_timeout_seconds"],
            on_start=on_start, on_heartbeat=on_heartbeat, env=environment,
        )
        report["independent_validator"] = outcome
        if outcome["return_code"] != 0 or outcome["reason"]:
            errors.append("Independent validator failed; inspect validator logs")
    report["accepted"] = not errors
    report["status"] = "succeeded" if not errors else "failed"
    return report
