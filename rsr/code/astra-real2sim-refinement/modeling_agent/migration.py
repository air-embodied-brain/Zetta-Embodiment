"""Plan portable Blender/MuJoCo commands without importing graphics libraries."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .config import ConfigError, object_fields, read_json, relative_artifact, resolve_path, text

PHYSICS_TASKS = {"PickUpTestTube", "PlaceBeaker", "PourWater", "PrepareSaltSolution", "Titration"}


def load_migration(path):
    path = Path(path).resolve()
    raw = object_fields(read_json(path), {"schema_version", "blender", "robot_assets", "tasks"}, "migration")
    if raw.get("schema_version") != 1 or not isinstance(raw.get("tasks"), list) or not raw["tasks"]:
        raise ConfigError("Migration requires schema_version 1 and a nonempty tasks list")
    blender = text(raw.get("blender", "blender"), "blender")
    if "/" in blender or "\\" in blender:
        blender = str(resolve_path(blender, path.parent))
    result = {"blender": blender, "tasks": []}
    result["robot_assets"] = resolve_path(raw["robot_assets"], path.parent) if raw.get("robot_assets") else None
    names, protected, outputs = set(), [], []
    for row in raw["tasks"]:
        row = object_fields(row, {"id", "source_artifacts", "replay_dir", "physics_dir", "source_status"}, "migration task")
        name = text(row.get("id"), "task.id")
        relative_artifact(name)
        if "/" in name or name.lower() in names:
            raise ConfigError("Migration task IDs must be distinct simple names")
        names.add(name.lower())
        task = {"id": name, "source_status": row.get("source_status", "unknown")}
        if task["source_status"] not in {"unknown", "succeeded", "failed", "blocked"}:
            raise ConfigError("Invalid source_status")
        for field in ("source_artifacts", "replay_dir", "physics_dir"):
            task[field] = resolve_path(row[field], path.parent) if row.get(field) else None
        if task["source_artifacts"] is None or task["replay_dir"] is None:
            raise ConfigError("Each migration task requires source_artifacts and replay_dir")
        protected.append(task["source_artifacts"])
        outputs.extend(p for p in (task["replay_dir"], task["physics_dir"]) if p is not None)
        result["tasks"].append(task)
    if result["robot_assets"]:
        protected.append(result["robot_assets"])
    for i, output in enumerate(outputs):
        for other in protected + outputs[i + 1:]:
            if output == other or output.is_relative_to(other) or other.is_relative_to(output):
                raise ConfigError("Migration output paths must not overlap inputs, robot assets or each other")
    return result


def commands(config, task, scripts, *, physics=False, reuse_export=False, preview=False):
    source, replay, output = task["source_artifacts"], task["replay_dir"], task["physics_dir"]
    if physics and (task["id"] not in PHYSICS_TASKS or output is None):
        raise ConfigError("Physics requires a supported task adapter and physics_dir")
    python = sys.executable
    sequence = []
    def blender(script, destination, extra=()):
        return [config["blender"], "-b", "-t", "4", "--python-exit-code", "1", "--python",
                str(scripts / script), "--", "--source", str(source / "scene.blend"),
                "--output", str(destination), *extra]
    def tool(script, *arguments):
        return [python, str(scripts / script), *map(str, arguments)]
    if not reuse_export:
        sequence.append(blender("export_blender_mujoco.py", replay, ["--task", task["id"]]))
    if physics:
        if not reuse_export:
            sequence.append(blender("extract_blender_physics.py", output))
        build = tool("build_mujoco_physics.py", "--task", task["id"], "--source-artifacts", source,
                     "--replay-dir", replay, "--output", output, "--source-status", task["source_status"])
        if config["robot_assets"]:
            build += ["--robot-assets", str(config["robot_assets"])]
        sequence.extend([build, tool("simulate_mujoco_physics.py", "--task-dir", output),
                         tool("render_mujoco_physics.py", "--task-dir", output, "--source-artifacts", source)])
        verifier = tool("verify_mujoco_physics.py", "--task-dir", output)
    else:
        sequence.append(tool("replay_mujoco.py", "--task-dir", replay, "--source-artifacts", source,
                             "--source-status", task["source_status"]))
        verifier = tool("verify_mujoco_migration.py", replay)
    if preview:
        sequence[-1].append("--preview")
    else:
        sequence.append(verifier)
    return sequence


def main(scripts, argv=None):
    parser = argparse.ArgumentParser(description="Run Blender/MuJoCo conversion from explicit local paths")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--physics", action="store_true")
    parser.add_argument("--reuse-export", action="store_true")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--gpu", help="EGL device ID; leave unset to use the runtime default")
    args = parser.parse_args(argv)
    try:
        config = load_migration(args.config)
        if args.tasks and set(args.tasks) - {row["id"] for row in config["tasks"]}:
            raise ConfigError("Unknown requested task")
        tasks = [row for row in config["tasks"] if not args.tasks or row["id"] in args.tasks]
        planned = [(task, commands(config, task, scripts, physics=args.physics,
                    reuse_export=args.reuse_export, preview=args.preview)) for task in tasks]
        environment = os.environ.copy()
        if args.gpu is not None:
            environment["MUJOCO_EGL_DEVICE_ID"] = args.gpu
        for task, sequence in planned:
            if not args.dry_run:
                for file in ["scene.blend", *[f"{kind}/{view}.mp4" for kind in ("real_rgb", "sim_rgb") for view in ("front", "left", "right")]]:
                    if not (task["source_artifacts"] / file).is_file():
                        raise ConfigError(f"Missing input: {task['source_artifacts'] / file}")
            for command in sequence:
                print(json.dumps({"task": task["id"], "argv": command}), flush=True)
                if not args.dry_run:
                    subprocess.run(command, check=True, env=environment)
        return 0
    except (ConfigError, OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Migration failed: {error}", file=sys.stderr)
        return 2
