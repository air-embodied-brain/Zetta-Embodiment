from __future__ import annotations

import time
from pathlib import Path

from .config import Config, ConfigError, read_json
from .executors import CodexExecutor, Context, MockExecutor, build_prompt
from .process import ProcessCleanupError, identity_alive
from .storage import RunLock, Store, atomic_json, now
from .validation import validate_result


class Scheduler:
    def __init__(self, config: Config, *, executor=None, log=print):
        self.config = config
        self.store = Store(config)
        self.executor = executor or (CodexExecutor() if config.executor["kind"] == "codex" else MockExecutor())
        self.log = log

    def context(self, task, attempt: int, previous_error: str) -> Context:
        root = self.config.run_root / "tasks" / task.id
        workspace = root / "workspace"
        return Context(self.config, task, workspace, workspace / "artifacts",
                       root / "attempts" / f"{attempt:04d}", attempt, previous_error)

    def _save(self, state):
        self.store.save(state)
        self.store.summary(state)

    def run(self, *, retry_failed: bool = False) -> int:
        with RunLock(self.config.run_root):
            state = self.store.initialize()
            self._recover(state)
            assignments_path = self.config.run_root / "external_assignments.json"
            assignments = read_json(assignments_path) if assignments_path.exists() else {}
            if (not isinstance(assignments, dict) or set(assignments) - set(state["tasks"])
                    or any(not isinstance(value, str) or not value.strip() for value in assignments.values())):
                raise ConfigError("Invalid external task assignments")
            (self.config.run_root / "stop.request.json").unlink(missing_ok=True)
            if retry_failed:
                for record in state["tasks"].values():
                    if record["status"] in {"failed", "blocked"}:
                        record["attempt_limit"] = len(record["attempts"]) + self.config.policy["max_attempts"]
                        record["status"] = "pending"
            state["status"] = "running"
            self._save(state)
            self.store.event("run_started")
            try:
                for task in self.config.tasks:
                    self._check_stop()
                    record = state["tasks"][task.id]
                    if record["status"] == "succeeded":
                        self.log(f"[skip] {task.id}: already accepted")
                        continue
                    if task.id in assignments:
                        record.update(status="assigned", message=f"Assigned to {assignments[task.id]}")
                        self._save(state)
                        self.log(f"[assigned] {task.id}: {assignments[task.id]}")
                        continue
                    if record["status"] == "assigned":
                        raise ConfigError(f"Task {task.id} has an external owner; restore its assignment before resuming")
                    if record["status"] in {"failed", "blocked"}:
                        self.log(f"[skip] {task.id}: {record['status']}; use --retry-failed to retry")
                        if self.config.policy["stop_on_failure"]:
                            break
                        continue
                    if not task.input_dir.is_dir():
                        record.update(status="blocked", message=f"Input directory not found: {task.input_dir}")
                        self.store.event("task_blocked", task_id=task.id, message=record["message"])
                        self._save(state)
                    else:
                        self._run_task(task, record, state)
                    if record["status"] != "succeeded" and self.config.policy["stop_on_failure"]:
                        break
            except KeyboardInterrupt:
                state["status"] = "interrupted"
                self._save(state)
                self.store.event("run_interrupted")
                self.log("Interrupted. Run the same command to continue from saved files.")
                return 130
            except Exception:
                state["status"] = "interrupted"
                self._save(state)
                raise
            succeeded = all(row["status"] == "succeeded" for row in state["tasks"].values())
            if any(row["status"] == "assigned" for row in state["tasks"].values()):
                state["status"] = "local_finished_with_external_tasks"
            else:
                state["status"] = "completed" if succeeded else "completed_with_failures"
            self._save(state)
            self.store.event("run_finished", status=state["status"])
            return 0 if succeeded else 1

    def _recover(self, state: dict) -> None:
        for task_id, record in state["tasks"].items():
            if record["status"] != "running":
                continue
            attempt = record["attempts"][-1]
            if identity_alive(attempt.get("process")):
                raise ConfigError(f"Task {task_id} still has a live executor. Stop it before resuming.")
            attempt.update(status="interrupted", ended_at=now())
            exhausted = len(record["attempts"]) >= record["attempt_limit"]
            record.update(status="failed" if exhausted else "pending",
                          message="Previous scheduler stopped; attempt remains counted. Inspect checkpoint before resuming.")
            self.store.event("task_recovered", task_id=task_id)
        self._save(state)

    def _check_stop(self):
        if (self.config.run_root / "stop.request.json").exists():
            raise KeyboardInterrupt

    def _run_task(self, task, record: dict, state: dict) -> None:
        while len(record["attempts"]) < record["attempt_limit"]:
            self._check_stop()
            number = len(record["attempts"]) + 1
            ctx = self.context(task, number, record["message"])
            ctx.workspace.mkdir(parents=True, exist_ok=True)
            ctx.artifacts.mkdir(parents=True, exist_ok=True)
            # A crash before state commit can leave an unused attempt directory.
            while ctx.attempt_dir.exists():
                number += 1
                ctx = self.context(task, number, record["message"])
            ctx.attempt_dir.mkdir(parents=True)
            (ctx.attempt_dir / "prompt.md").write_text(build_prompt(ctx), encoding="utf-8")
            atomic_json(ctx.attempt_dir / "result-schema.json", self.config.manifest()["result_schema"])
            attempt = {"number": number, "directory": str(ctx.attempt_dir),
                       "status": "running", "started_at": now(), "process": None}
            record["attempts"].append(attempt)
            record["status"] = "running"
            self._save(state)
            self.store.event("attempt_started", task_id=task.id, attempt=number)
            self.log(f"[start] {task.id}, attempt {number}; logs: {ctx.attempt_dir}")

            def started(identity):
                attempt["process"] = identity
                self.store.save(state)

            def heartbeat():
                self._check_stop()
                attempt["heartbeat_at"] = now()
                self.store.save(state)
                self.log(f"[running] {task.id}, attempt {number}")

            try:
                execution = self.executor.execute(ctx, on_start=started, on_heartbeat=heartbeat)
                atomic_json(ctx.attempt_dir / "execution.json", execution)
                validation = validate_result(ctx, execution, on_start=started, on_heartbeat=heartbeat)
            except KeyboardInterrupt:
                attempt.update(status="interrupted", ended_at=now(), process=None)
                exhausted = len(record["attempts"]) >= record["attempt_limit"]
                record.update(status="failed" if exhausted else "pending",
                              message="Interrupted; attempt remains counted. Continue using checkpoint.md and existing work.")
                self._save(state)
                raise
            except ProcessCleanupError:
                raise
            except Exception as exc:
                validation = {"accepted": False, "status": "failed", "errors": [f"{type(exc).__name__}: {exc}"]}
            atomic_json(ctx.attempt_dir / "validation.json", validation)
            attempt.update(status=validation["status"], ended_at=now(), process=None)
            record["message"] = validation.get("summary", "Accepted") if validation["accepted"] else "; ".join(validation["errors"])
            if validation["accepted"]:
                record["status"] = "succeeded"
            elif validation["status"] == "blocked":
                record["status"] = "blocked"
            elif len(record["attempts"]) >= record["attempt_limit"]:
                record["status"] = "failed"
            else:
                record["status"] = "pending"
            self._save(state)
            self.store.event("attempt_finished", task_id=task.id, attempt=number, status=attempt["status"], message=record["message"])
            self.log(f"[{record['status']}] {task.id}: {record['message']}")
            if record["status"] != "pending":
                return
            time.sleep(self.config.policy["retry_delay_seconds"])
        record.update(status="failed", message="Attempt budget exhausted")
        self._save(state)
