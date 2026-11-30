"""Offline differential PRM evidence; importing this module needs no GPU stack."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import math
import time
from pathlib import Path
from typing import Protocol

from zetta.evolution.jsonio import atomic_write_json, canonical_sha256, file_sha256

CAMERAS = ("front_rgb", "left_rgb", "right_rgb")
FEATURE = "visual.prm.delta"


def public_score_evidence(payload: dict) -> dict:
    """Expose RGB-derived scores without filesystem/model provenance or raw text."""
    if payload.get("schema_version") != "arx.prm_scores.v1":
        raise ValueError("unsupported PRM evidence schema")
    rows = []
    for item in payload["rows"]:
        if type(item.get("step_index")) is not int or not isinstance(item.get("observation_id"), str):
            raise ValueError("invalid PRM evidence identity")
        valid, value = item.get("valid"), item.get("value")
        if type(valid) is not bool or (valid and (type(value) not in (int, float) or not -1 <= value <= 1)) or (not valid and value is not None):
            raise ValueError("invalid PRM evidence value")
        rows.append({key: item[key] for key in ("step_index", "observation_id", "valid", "value")})
    return {"schema_version": "arx.prm_scores.v1", "feature": FEATURE, "rows": rows}


class DifferentialJudge(Protocol):
    """Reusable online seam: submit eight ordered images for each transition."""

    def inference_batch(self, batch_data: list[dict]) -> list[dict]: ...


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text())
    allowed = {"repo", "checkpoint", "goal_image", "task_instruction", "interval", "sample_period_s",
               "batch_size", "tensor_parallel_size", "python", "timeout_s",
               "gpu_memory_gib", "gpu_devices", "max_model_len", "enforce_eager"}
    if not isinstance(config, dict) or set(config) - allowed:
        raise ValueError("unexpected PRM configuration fields")
    for key in ("repo", "checkpoint", "goal_image"):
        value = Path(config[key]).expanduser()
        config[key] = str((path.parent / value).resolve() if not value.is_absolute() else value.resolve())
        if not Path(config[key]).exists():
            raise ValueError(f"missing PRM input: {key}")
    if not Path(config["checkpoint"]).is_dir() or not Path(config["goal_image"]).is_file():
        raise ValueError("PRM checkpoint must be a directory and goal_image a file")
    if not isinstance(config.get("task_instruction"), str) or not config["task_instruction"].strip():
        raise ValueError("PRM task_instruction must be nonempty")
    for key, default in (("batch_size", 4), ("tensor_parallel_size", 1),
                         ("timeout_s", 1800), ("max_model_len", 8192)):
        config.setdefault(key, default)
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"PRM {key} must be a positive integer")
    # `interval` was the old observation-count stride. Accept only its default
    # value so frozen configs remain readable, but time-based sampling wins.
    if "interval" in config and config["interval"] != 1:
        raise ValueError("PRM interval is obsolete; use sample_period_s")
    config.pop("interval", None)
    config.setdefault("sample_period_s", 1)
    if config["sample_period_s"] != 1:
        raise ValueError("PRM sample_period_s currently must be 1")
    config.setdefault("gpu_memory_gib", 32)
    budget = config["gpu_memory_gib"]
    if type(budget) not in (int, float) or not math.isfinite(budget) or budget <= 0:
        raise ValueError("PRM gpu_memory_gib must be a finite positive number")
    config.setdefault("enforce_eager", True)
    if type(config["enforce_eager"]) is not bool:
        raise ValueError("PRM enforce_eager must be boolean")
    devices = config.get("gpu_devices")
    if devices is not None and (not isinstance(devices, list) or not devices or
                               any(not isinstance(value, str) or not re.fullmatch(r"\d+|GPU-[A-Za-z0-9-]+", value) for value in devices) or
                               len(set(devices)) != len(devices)):
        raise ValueError("PRM gpu_devices must be distinct GPU index/UUID strings")
    return config


def score_transition(judge: DifferentialJudge, *, task: str, images: list[str], request_id: str) -> dict:
    """Future online callers can use the same differential input/output contract."""
    if len(images) != 8:
        raise ValueError("PRM requires start, goal, before three views, after three views")
    outputs = judge.inference_batch([{"id": request_id, "task": task, "image": images}])
    if len(outputs) != 1 or outputs[0].get("id") != request_id:
        raise ValueError("PRM response identity mismatch")
    return parse_score(outputs[0].get("pred"))


def parse_score(raw: object) -> dict:
    match = re.fullmatch(r"\s*<score>([+-]?(?:\d+(?:\.\d*)?|\.\d+))%</score>\s*", raw) if isinstance(raw, str) else None
    numeric = float(match[1]) if match is not None else None
    valid = numeric is not None and math.isfinite(numeric) and abs(numeric) <= 100
    return {"valid": valid, "value": numeric / 100 if valid else None,
            "reason": None if valid else "invalid_model_output"}


def _judge(config: dict) -> DifferentialJudge:
    source = Path(config["repo"]) / "eval/prm_judge/prm/dopamine_inference.py"
    spec = importlib.util.spec_from_file_location("arx_external_dopamine", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Override upstream's hardcoded 90% allocation without modifying its repo.
    original_llm = module.LLM
    def bounded_llm(*args, **kwargs):
        import torch
        totals = [torch.cuda.get_device_properties(index).total_memory
                  for index in range(config["tensor_parallel_size"])]
        utilization = config["gpu_memory_gib"] * (1024 ** 3) / max(totals)
        if not 0 < utilization < 1:
            raise ValueError("PRM GPU memory budget must be smaller than device capacity")
        kwargs.update(gpu_memory_utilization=utilization,
                      max_model_len=config["max_model_len"],
                      max_num_seqs=config["batch_size"],
                      max_num_batched_tokens=config["max_model_len"],
                      # These match GRMInference's intended image bounds. Its
                      # separate chat-template processor does not configure
                      # vLLM's vision processor or its profiling dummy images.
                      mm_processor_kwargs={**kwargs.get("mm_processor_kwargs", {}),
                                           "min_pixels": 12544, "max_pixels": 76800,
                                           "size": {"shortest_edge": 12544, "longest_edge": 76800}},
                      enforce_eager=config["enforce_eager"])
        print(f"PRM vLLM memory fraction={utilization:.4f}, "
              f"max_num_seqs={config['batch_size']}, enforce_eager={config['enforce_eager']}", flush=True)
        return original_llm(*args, **kwargs)
    module.LLM = bounded_llm
    return module.GRMInference(config["checkpoint"], tensor_parallel_size=config["tensor_parallel_size"])


def score_recorded_episode(attempt: Path, config_path: Path, *, judge: DifferentialJudge | None = None) -> dict:
    """Score a sealed visual manifest and publish one immutable evidence artifact."""
    attempt = attempt.resolve()
    config = load_config(config_path.resolve())
    manifest_path = attempt / "visual-timestep-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema_version") != "arx.visual_timestep_manifest.v1":
        raise ValueError("unsupported PRM visual manifest")
    steps = manifest["timesteps"]
    if not steps or any(type(s.get("step_index")) is not int for s in steps):
        raise ValueError("invalid PRM observation steps")
    if any(a["step_index"] >= b["step_index"] for a, b in zip(steps, steps[1:])):
        raise ValueError("PRM observations must be strictly ordered")
    if len({s["observation_id"] for s in steps}) != len(steps):
        raise ValueError("duplicate PRM observation identity")
    timing_path = attempt / "privileged_observations.jsonl"
    if not timing_path.is_file():
        raise ValueError("PRM integer-second sampling requires privileged_observations.jsonl")
    timing = {}
    for line_number, line in enumerate(timing_path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        identity = (item.get("step_index"), item.get("observation_id"))
        value = item.get("privileged", {}).get("simulation", {}).get("time_s")
        if identity in timing or type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"invalid PRM simulation time at line {line_number}")
        timing[identity] = float(value)
    times = []
    for step in steps:
        identity = (step["step_index"], step["observation_id"])
        if identity not in timing:
            raise ValueError("missing PRM simulation time for visual observation")
        times.append(timing[identity])
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("PRM simulation timestamps must increase strictly")
    hashes = {}
    frames = []
    for step in steps:
        views = {v["camera"]: v for v in step["views"]}
        if len(views) != len(step["views"]) or not set(CAMERAS) <= set(views):
            raise ValueError("PRM needs front_rgb, left_rgb and right_rgb at every observation")
        ordered = []
        for camera in CAMERAS:
            view = views[camera]
            path = (attempt / view["path"]).resolve()
            if not path.is_relative_to(attempt) or not path.is_file():
                raise ValueError("PRM image must be an episode-local file")
            sha = file_sha256(path)
            if view["rgb_frame_id"] != "rgb-" + sha:
                raise ValueError("PRM image digest mismatch")
            hashes[view["path"]] = sha
            ordered.append(str(path))
        frames.append(ordered)
    source = Path(config["repo"]) / "eval/prm_judge/prm/dopamine_inference.py"
    metadata = {"config_sha256": canonical_sha256(config), "manifest_sha256": file_sha256(manifest_path),
                "timing_sha256": file_sha256(timing_path),
                "inference_sha256": file_sha256(source), "goal_sha256": file_sha256(config["goal_image"]),
                "checkpoint": config["checkpoint"], "camera_order": list(CAMERAS), "image_sha256": hashes,
                "semantics": "signed model percentage / 100; integer-second frame versus frame one second earlier; other frames null"}
    metadata["checkpoint_sha256"] = {
        str(path.relative_to(config["checkpoint"])): file_sha256(path)
        for path in sorted(Path(config["checkpoint"]).iterdir())
        if path.is_file() and path.suffix in {".json", ".safetensors", ".txt"}
    }
    output = attempt / "prm_scores.json"
    if output.exists():
        existing = json.loads(output.read_text())
        if existing.get("metadata") != metadata:
            raise ValueError("existing PRM evidence differs from requested inputs")
        return {"path": "prm_scores.json", "sha256": file_sha256(output)}
    # Floating simulator accumulation makes 40 s appear as 39.99999999998.
    # Only accept observations effectively located on an integer second.
    integer_indices = {}
    for index, value in enumerate(times):
        second = round(value)
        if second >= 0 and abs(value - second) <= 1e-6:
            if second in integer_indices:
                raise ValueError("multiple PRM observations at one integer second")
            integer_indices[second] = index
    samples, sample_rows, rows = [], [], []
    for index, step in enumerate(steps):
        step = steps[index]
        row = {"step_index": step["step_index"], "observation_id": step["observation_id"],
               "simulation_time_s": times[index], "feature": FEATURE,
               "valid": False, "value": None, "reason": "not_integer_second"}
        second = round(times[index])
        if integer_indices.get(second) == index:
            row["integer_second"] = second
            before = integer_indices.get(second - 1)
            if before is None:
                row["reason"] = "no_previous_integer_second"
            else:
                row.update(before_step_index=steps[before]["step_index"],
                           before_observation_id=steps[before]["observation_id"],
                           before_simulation_time_s=times[before], reason="pending")
                sample_rows.append(index)
                samples.append({"id": step["observation_id"], "task": config["task_instruction"],
                                "image": [frames[0][0], config["goal_image"], *frames[before], *frames[index]]})
        rows.append(row)
    if samples:
        judge = judge or _judge(config)
        for start in range(0, len(samples), config["batch_size"]):
            batch = samples[start:start + config["batch_size"]]
            predictions = judge.inference_batch(batch)
            if [p.get("id") for p in predictions] != [s["id"] for s in batch]:
                raise ValueError("PRM batch response identity mismatch")
            for offset, prediction in enumerate(predictions):
                raw = prediction.get("pred")
                rows[sample_rows[start + offset]].update(parse_score(raw), raw_prediction=raw)
    atomic_write_json(output, {"schema_version": "arx.prm_scores.v1", "metadata": metadata, "rows": rows})
    return {"path": "prm_scores.json", "sha256": file_sha256(output)}


def run_offline_prm(attempt: Path, config_path: Path) -> dict:
    """Always isolate the heavy model process from the rollout/Gateway runtime."""
    config = load_config(config_path.resolve())
    if (attempt / "prm_scores.json").exists():
        # Validate immutable cached evidence without reserving/loading a GPU.
        return score_recorded_episode(attempt, config_path)
    from robots.arx.prm_gpu import gpu_lease
    script = Path(__file__).resolve().parents[2] / "scripts/deployment/score_arx_prm.py"
    deadline = time.monotonic() + config["timeout_s"]
    with gpu_lease(config, deadline) as devices:
        # vLLM parses CUDA_VISIBLE_DEVICES as numeric host indices in this
        # environment. UUIDs remain the stable identity used by the lease.
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(gpu["index"] for gpu in devices))
        process = subprocess.Popen([config.get("python", sys.executable), str(script), "--episode", str(attempt.resolve()),
                                    "--config", str(config_path.resolve()), "--gpu-assigned"],
                                   env=env, start_new_session=True)
        try:
            code = process.wait(timeout=max(0, deadline - time.monotonic()))
            if code:
                raise subprocess.CalledProcessError(code, process.args)
        finally:
            # Clean up vLLM workers before releasing the device lease, also on success.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
    return {"path": "prm_scores.json", "sha256": file_sha256(attempt / "prm_scores.json")}
