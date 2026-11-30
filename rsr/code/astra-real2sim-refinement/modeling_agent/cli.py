from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import ConfigError, DEFAULT_CHECKS, DEFAULT_FILES, load_config, read_json
from .doctor import check_environment
from .executors import build_prompt
from .scheduler import Scheduler
from .storage import atomic_json, now


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Local serial 3D Modeling Agent (Codex CLI)")
    sub = root.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", help="Create an ordered task configuration")
    init.add_argument("--config", type=Path, required=True)
    init.add_argument("--input", action="append", required=True, type=Path, help="Repeat in execution order")
    init.add_argument("--run-root", type=Path)
    init.add_argument("--episode", type=int, default=0)
    init.add_argument("--executor", choices=["codex", "mock"], default="codex")
    for name in ("doctor", "run", "status", "stop"):
        command = sub.add_parser(name)
        command.add_argument("--config", required=True, type=Path)
        if name == "run":
            command.add_argument("--dry-run", action="store_true", help="Print tasks without writing run state or calling Codex")
            command.add_argument("--retry-failed", action="store_true", help="Grant failed/blocked tasks a fresh retry budget")
        if name == "status":
            command.add_argument("--json", action="store_true")
    return root


def initialize(args) -> int:
    path = args.config.resolve()
    if path.exists():
        raise ConfigError(f"Refusing to overwrite existing config: {path}")
    tasks = [{"id": source.name, "input_dir": str(source.resolve()), "episode": args.episode}
             for source in args.input]
    config = {
        "schema_version": 1,
        "run_root": str(args.run_root.resolve()) if args.run_root else "../runs/modeling",
        "executor": {"kind": args.executor, "command": ["codex"], "model": None,
                     "reasoning_effort": None, "sandbox": "workspace-write", "timeout_seconds": 21600},
        "policy": {"max_attempts": 3, "retry_delay_seconds": 5, "stop_on_failure": False},
        "acceptance": {"required_files": DEFAULT_FILES if args.executor == "codex" else ["receipt.txt"],
                       "required_checks": DEFAULT_CHECKS if args.executor == "codex" else ["demonstration"]},
        "shared_context": "", "tasks": tasks,
    }
    if not tasks or len({task["id"].lower() for task in tasks}) != len(tasks):
        raise ConfigError("Input directory names must be distinct task IDs")
    if args.episode < 0:
        raise ConfigError("episode must be nonnegative")
    atomic_json(path, config)
    try:
        load_config(path)
    except Exception:
        path.unlink()
        raise
    print(f"Created {path}")
    return 0


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "init":
            return initialize(args)
        config = load_config(args.config)
        if args.command == "doctor":
            report = check_environment(config)
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return 0 if report["ready"] else 2
        if args.command == "status":
            state_path = config.run_root / "state.json"
            if not state_path.exists():
                print("Not started")
                return 0
            state = read_json(state_path)
            if args.json:
                print(json.dumps(state, indent=2, ensure_ascii=False))
            else:
                print(f"Run: {state['status']} ({state['executor_kind']})")
                for task_id, row in state["tasks"].items():
                    print(f"{task_id:24} {row['status']:12} attempts={len(row['attempts'])}  {row['message']}")
                print(f"Report: {config.run_root / 'summary.md'}")
            return 0
        if args.command == "stop":
            state_path = config.run_root / "state.json"
            if not state_path.exists() or read_json(state_path)["status"] != "running":
                print("No running queue recorded")
                return 0
            atomic_json(config.run_root / "stop.request.json", {"requested_at": now()})
            print("Stop requested; the active process tree will stop at the next heartbeat")
            return 0
        if args.dry_run:
            scheduler = Scheduler(config)
            print(f"Executor: {config.executor['kind']}; run root: {config.run_root}")
            for index, task in enumerate(config.tasks, 1):
                ctx = scheduler.context(task, 1, "")
                print(f"{index}. {task.id}, episode={task.episode}, input_exists={task.input_dir.is_dir()}")
                print(f"   input: {task.input_dir}\n   workspace: {ctx.workspace}")
            print(f"Prompt: {len(build_prompt(scheduler.context(config.tasks[0], 1, '')))} characters for first task")
            return 0
        report = check_environment(config)
        if not report["ready"]:
            for error in report["errors"]:
                print(error, file=sys.stderr)
            return 2
        return Scheduler(config).run(retry_failed=args.retry_failed)
    except (ConfigError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
