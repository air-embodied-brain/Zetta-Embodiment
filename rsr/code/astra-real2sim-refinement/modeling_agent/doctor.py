from __future__ import annotations

import os
import shutil
import subprocess
import tomllib
from pathlib import Path

from .config import Config
from .process import resolve_command


def provider_status(*, home: Path | None = None, environment=None) -> dict:
    """Read only routing metadata; never return URLs, tokens, or config contents."""
    environment = os.environ if environment is None else environment
    home = home or Path(environment.get("CODEX_HOME") or Path.home() / ".codex")
    path = home / "config.toml"
    config = tomllib.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}
    profile = config.get("profiles", {}).get(config.get("profile", ""), {})
    provider_id = profile.get("model_provider", config.get("model_provider", "openai"))
    provider = config.get("model_providers", {}).get(provider_id, {})
    env_key = provider.get("env_key")
    requires_auth = provider.get("requires_openai_auth", provider_id == "openai")
    result = {
        "config_path": str(path), "provider": provider_id,
        "model": profile.get("model", config.get("model", "CLI default")),
        "reasoning_effort": profile.get("model_reasoning_effort", config.get("model_reasoning_effort", "CLI default")),
        "wire_api": provider.get("wire_api", "responses"),
        "requires_openai_auth": bool(requires_auth),
        "auth_status": "login_check_required" if requires_auth else "provider_managed",
        "auth_ready": None,
    }
    if not requires_auth:
        if env_key:
            result.update(auth_status=f"environment:{env_key}", auth_ready=bool(environment.get(env_key)))
        elif provider.get("experimental_bearer_token"):
            result.update(auth_status="configured_bearer_token", auth_ready=True)
    return result


def check_environment(config: Config) -> dict:
    report = {"ready": True, "errors": [], "warnings": [], "executor": config.executor["kind"],
              "inputs": [{"task_id": task.id, "exists": task.input_dir.is_dir(),
                          "path": str(task.input_dir)} for task in config.tasks]}
    if config.executor["kind"] == "mock":
        report["warnings"].append("MOCK mode: no model, video, or physics work is performed")
        return report
    try:
        command = resolve_command(config.executor["command"])
        report["command"] = command
        options = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        version = subprocess.run([*command, "--version"], capture_output=True, timeout=20, **options)
        if version.returncode:
            raise ValueError("Codex --version failed")
        report["cli_version"] = version.stdout.decode("utf-8", errors="replace").strip()
        provider = provider_status()
        report["provider"] = provider
        if provider["requires_openai_auth"]:
            login = subprocess.run([*command, "login", "status"], capture_output=True, timeout=20, **options)
            provider["auth_ready"] = login.returncode == 0
        if provider["auth_ready"] is False:
            message = ("Codex authentication is unavailable; run codex login"
                       if provider["requires_openai_auth"] else
                       f"Provider credential missing ({provider['auth_status']}); export it before launching")
            report["errors"].append(message)
        elif provider["auth_ready"] is None:
            report["warnings"].append("Provider manages authentication; connectivity is only known after an actual request")
        report["blender"] = shutil.which("blender")
        if not report["blender"]:
            report["warnings"].append("Blender not on PATH; provide its absolute path in shared_context")
        report["warnings"].append("This check does not make a model request or verify relay connectivity")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        report["errors"].append(f"Preflight failed: {exc}")
    for row in report["inputs"]:
        if not row["exists"]:
            report["warnings"].append(f"Missing input will be marked blocked: {row['task_id']}")
    report["ready"] = not report["errors"]
    return report
