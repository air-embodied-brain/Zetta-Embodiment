from __future__ import annotations

import os
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Callable

import psutil

from .config import ConfigError


class ProcessCleanupError(RuntimeError):
    pass


def resolve_command(command: list[str]) -> list[str]:
    """Resolve npm's Windows Codex shim to its executable without shell=True."""
    program = command[0]
    found = shutil.which(program)
    if found is None:
        raise ConfigError(f"Executable not found: {program}")
    path = Path(found)
    if os.name == "nt" and path.suffix.lower() in {".cmd", ".bat", ".ps1"}:
        if path.stem.lower() == "codex":
            vendor = path.parent / "node_modules" / "@openai" / "codex"
            native = sorted(vendor.glob("node_modules/@openai/codex-*/vendor/*/bin/codex.exe"))
            if native:
                return [str(native[0]), *command[1:]]
            script = vendor / "bin" / "codex.js"
            node = shutil.which("node")
            if node and script.is_file():
                return [node, str(script), *command[1:]]
        raise ConfigError("Use a native executable or [python, script.py], not a Windows shell wrapper")
    return [str(path), *command[1:]]


def identity_alive(identity: dict | None) -> bool:
    if not identity:
        return False
    try:
        process = psutil.Process(identity["pid"])
        if abs(process.create_time() - identity["create_time"]) >= 0.01:
            return False
        # Windows can retain a terminated PID while another handle still exists.
        if os.name == "nt":
            from .windows_job import process_running
            return process_running(identity["pid"])
        try:
            process.wait(timeout=0)
            return False
        except psutil.TimeoutExpired:
            return True
    except psutil.NoSuchProcess:
        return False


def run_process(
    command: list[str], *, cwd: Path, stdin_path: Path | None,
    stdout_path: Path, stderr_path: Path, timeout: float, heartbeat: float = 30,
    on_start: Callable[[dict], None] | None = None,
    on_heartbeat: Callable[[], None] | None = None,
    env: dict | None = None,
) -> dict:
    """Run exactly one foreground process and reap its contained descendants."""
    started = time.monotonic()
    process = None
    identity = None
    job = None
    options = {"start_new_session": True} if os.name != "nt" else {
        "creationflags": subprocess.CREATE_NO_WINDOW | 0x00000004,
    }
    if os.name == "nt":
        from .windows_job import WindowsJob
        job = WindowsJob()
    stdin = stdin_path.open("rb") if stdin_path else open(os.devnull, "rb")
    reason = None
    try:
        with stdin, stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
            process = subprocess.Popen(command, cwd=cwd, stdin=stdin, stdout=stdout,
                                       stderr=stderr, env=env, shell=False, **options)
            try:
                identity = {"pid": process.pid, "create_time": psutil.Process(process.pid).create_time()}
            except psutil.NoSuchProcess:
                identity = None
            if on_start and identity:
                on_start(identity)
            if job:
                job.attach_and_resume(process)
            next_heartbeat = started + heartbeat
            while process.poll() is None:
                elapsed = time.monotonic() - started
                if elapsed >= timeout:
                    reason = "timeout"
                    break
                if time.monotonic() >= next_heartbeat:
                    if on_heartbeat:
                        on_heartbeat()
                    next_heartbeat = time.monotonic() + heartbeat
                time.sleep(min(0.2, max(0.01, timeout - elapsed)))
    finally:
        try:
            if job:
                job.close()
            if process:
                if os.name != "nt":
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=15)
                if os.name == "nt":
                    process._handle.Close()
                    deadline = time.monotonic() + 15
                    while identity_alive(identity):
                        if time.monotonic() >= deadline:
                            raise TimeoutError("Executor termination has not settled")
                        time.sleep(0.01)
        except Exception as exc:
            raise ProcessCleanupError("Cannot confirm process cleanup; queue halted") from exc
    return {"return_code": process.returncode, "reason": reason,
            "elapsed_seconds": round(time.monotonic() - started, 3)}
