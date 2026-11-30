"""Create an independent parameterized episode, without VLA or gateway setup."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

from .parameterization import edit_stage, read, validate_changes, validate_fixed_prims, write


def _refresh_checksums(bundle):
    """Refresh existing episode seals using the original reseal ordering."""
    def digest(path):
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        return h.hexdigest()
    execution_path = bundle / "pi05_execution.json"
    if execution_path.is_file():
        execution = read(execution_path)
        for key, name in (("task_sha256", "task.yaml"),
                          ("scene_xml_sha256", "scene.xml"),
                          ("mapping_sha256", "mapping.json")):
            if key in execution:
                execution[key] = digest(bundle / name)
        for name in execution.get("simulator_files_sha256", {}):
            path = (bundle / name).resolve(strict=True)
            if not path.is_relative_to(bundle):
                raise ValueError("simulator checksum path escapes episode")
            execution["simulator_files_sha256"][name] = digest(path)
        write(execution_path, execution)
    backend_path = bundle / "pi05_backend.json"
    if backend_path.is_file():
        backend = read(backend_path)
        if backend.get('schema_version')=='arx.pi05.backend.v1':
            from robots.arx.pi05.execution import ExecutionConfig
            execution_file=(bundle/backend['execution_config']).resolve(strict=True)
            if not execution_file.is_relative_to(bundle.resolve()):
                raise ValueError('execution configuration escapes prepared episode')
            validated=ExecutionConfig.model_validate(read(execution_file))
            # Robot migration may replace calibration. This field describes
            # that execution state, not checkpoint identity or a new calibration.
            backend['state_profile']=validated.calibration.state_profile
        backend["execution_config_sha256"] = digest(bundle / backend["execution_config"])
        write(backend_path, backend)
    files = sorted(p for p in bundle.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (bundle / "SHA256SUMS").write_text("".join(
        f"{digest(p)}  {p.relative_to(bundle).as_posix()}\n" for p in files))


def load_contract(episode, contract=None):
    """Load an explicit contract or the episode task's bundled contract."""
    episode = Path(episode).resolve(strict=True)
    if contract is None:
        task = read(episode / "task.yaml")
        relative = Path(task.get("parameterization", "parameterization.json"))
        path = (episode / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(episode):
            raise ValueError("task parameterization must be a path inside the episode")
    else:
        path = Path(contract).resolve(strict=True)
    if not path.is_file():
        raise ValueError("episode has no parameterization contract; provide an explicit contract")
    spec = read(path)
    validate_changes(spec, {})
    return spec


def prepare_episode(episode, output, changes=None, *, contract=None, robot_state=None):
    """Validate permitted world-frame deltas and apply them to a fresh copy.

    Translation uses metres; XYZ rotation uses degrees about each object's
    primary-prim pivot. Attachment propagation follows the declared contract.
    """
    episode = Path(episode).resolve(strict=True)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    if output.is_relative_to(episode):
        raise ValueError("output cannot be inside the source episode")
    changes = {} if changes is None else changes
    spec = load_contract(episode, contract) if changes or contract is not None or robot_state is None else None
    if spec is not None:
        validate_changes(spec, changes)
        validate_fixed_prims(read(episode / 'isaacsim.json'), spec, changes)
    if robot_state is not None:
        from .robot_config import load_robot_configuration
        load_robot_configuration(episode, robot_state) # Validate before copying or editing.
    # USD must be available before creating any output. The CLI starts Isaac
    # when necessary; callers inside a session can use the already loaded USD.
    from pxr import Usd  # noqa: F401

    shutil.copytree(episode, output, symlinks=False)
    try:
        if spec is not None:
            edit_stage(output, spec, changes)
            write(output / "parameterization.json", spec)
            task = read(output / "task.yaml")
            task["parameterization"] = "parameterization.json"
            write(output / "task.yaml", task)
        if robot_state is not None:
            from .robot_config import configure_episode
            configure_episode(output, robot_state)
        write(output / "parameterization_applied.json", {
            "source_episode": str(episode), "changes": changes, "initial_robot_state_overrides": robot_state,
            "units": "world metres and degrees; deltas relative to source episode"})
        _refresh_checksums(output)
    except BaseException as exc:
        write(output / "PARAMETERIZATION_FAILED.json", {
            "error": f"{type(exc).__name__}: {exc}"})
        raise
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--changes", type=Path)
    parser.add_argument("--robot-state", type=Path, help="Absolute initial robot state overrides as JSON")
    parser.add_argument("--contract", type=Path)
    args = parser.parse_args()
    if args.changes is None and args.robot_state is None:parser.error("Provide --changes and/or --robot-state")
    app = None
    try:
        try:
            from pxr import Usd  # noqa: F401
        except ImportError:
            from .session import ManipulationSession
            os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "Y")
            os.environ.setdefault("ISAACSIM_ACCEPT_EULA", "Y")
            from isaacsim import SimulationApp
            gpu = ManipulationSession._select_gpu()
            config = {"headless": True}
            if gpu is not None:
                config.update(active_gpu=gpu, physics_gpu=gpu, multi_gpu=False)
            app = SimulationApp(config)
        result = prepare_episode(args.episode, args.output, read(args.changes) if args.changes else {},
                                 contract=args.contract, robot_state=read(args.robot_state) if args.robot_state else None)
        print(json.dumps({"episode": str(result)}), flush=True)
    finally:
        if app is not None:
            app.close()


if __name__ == "__main__":
    main()
