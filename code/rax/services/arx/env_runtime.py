"""Persisted Env-agent curriculum runtime for ARX simulation variants.

The runtime is intentionally not a Robo-agent.  It prepares a contract-checked
episode variant, records the hand-off, and waits for an external rollout
executor to report an outcome.
"""

from __future__ import annotations

from dataclasses import asdict
from enum import Enum
import json
from math import degrees
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Callable, Mapping

from services.env_agent.contracts import RolloutOutcome, RolloutStatus, TargetState
from services.env_agent.pen_room import CandidateGroupConfig, PenRoomTargetSampler, PlacementHistory


STATE_SCHEMA = "arx.env_agent_state.v1"
_EXECUTION_STATUSES = {"awaiting_rollout", "running", "stopped", "failed"}


def _jsonable(value):
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    return value


def _atomic_json(path: Path, value: Mapping[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_jsonable(value), indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


class EnvSimulationRuntime:
    """Choose, materialize, and track Env-agent simulation variants."""

    def __init__(
        self,
        source_episode: Path,
        run_root: Path,
        *,
        config: CandidateGroupConfig | None = None,
        materializer: Callable[[Path, Path, dict[str, object]], Path] | None = None,
    ) -> None:
        self.source_episode = Path(source_episode).resolve(strict=True)
        self.run_root = Path(run_root).resolve()
        self.run_root.mkdir(parents=True, exist_ok=True)
        self.variants = self.run_root / "variants"
        self.variants.mkdir(exist_ok=True)
        self.state_path = self.run_root / "env-agent-state.json"
        self.history_path = self.run_root / "env-agent-history.jsonl"
        existing_state = self._read_existing_state()
        saved_config = (
            CandidateGroupConfig(**existing_state["candidate_config"])
            if existing_state is not None
            else None
        )
        if config is not None and saved_config is not None and config != saved_config:
            raise ValueError("requested candidate configuration differs from persisted state")
        self.config = config or saved_config or CandidateGroupConfig()
        self.sampler = PenRoomTargetSampler.from_run_directory(
            self.source_episode.parent, config=self.config
        )
        self.materializer = materializer or _prepare_episode
        self.preview_generator = _capture_preview if materializer is None else None
        self.history = PlacementHistory()
        self._load_history()
        self.state = existing_state or self._initialize_state()

    def prepare_next(self) -> dict[str, object]:
        if self.state.get("current") is not None:
            return self.state
        target = self.sampler.sample_next(self.history)
        candidates = self.sampler.sample_group(self.history)
        group = int(target.acceptance["candidate_group"])
        slot = str(target.scene_parameters["pen"]["placement_slot"])
        variant_path = self.variants / f"g{group:03d}-{slot.lower()}"
        changes = self._changes_from_target(target)
        current = {
            "candidate_group": group,
            "placement_slot": slot,
            "curriculum_mode": target.acceptance["curriculum_mode"],
            "difficulty": target.difficulty,
            "target_state": _jsonable(asdict(target)),
            "candidate_group_targets": _jsonable([asdict(candidate) for candidate in candidates]),
            "variant_path": str(variant_path),
            "changes": changes,
            "phase": "reset_instruction_published",
            "execution_status": "not_started",
            "trial_root": None,
        }
        self.state["current"] = current
        self._event("candidate_selected", candidate_group=group, placement_slot=slot)
        self._event("reset_instruction_published", target_state=current["target_state"])
        self._persist()
        self._event("reset_execution_started", variant_path=str(variant_path))
        self._persist()
        if not variant_path.exists():
            self.materializer(self.source_episode, variant_path, changes)
        if self.preview_generator is not None:
            preview = self.preview_generator(variant_path, self.run_root / "previews")
            if preview is not None:
                current["scene_preview"] = {
                    "camera": "front_rgb",
                    "path": str(preview),
                    "url": f"/preview/{preview.name}",
                }
                self._event("scene_preview_captured", preview_path=str(preview))
                self._persist()
        return self.reconcile_reset()

    def reconcile_reset(self) -> dict[str, object]:
        """Finish reset verification after a materializer process has returned."""
        current = self._require_current()
        if current.get("phase") == "task_instruction_published":
            return self.state
        if current.get("phase") != "reset_instruction_published":
            raise RuntimeError("current lifecycle state is not a pending reset")
        verification = self._verify_variant(Path(current["variant_path"]), current["changes"])
        current["reset_verification"] = verification
        if not verification["matched"]:
            current["phase"] = "reset_verification_failed"
            self._event("reset_verification_failed", **verification)
            self._persist()
            return self.state
        self._event("reset_verified", **verification)
        current["phase"] = "task_instruction_published"
        current["execution_status"] = "awaiting_rollout"
        self._event("task_instruction_published", instruction=current["target_state"]["task_instruction"])
        self._persist()
        return self.state

    def update_execution(self, status: str, *, trial_root: str | None = None) -> dict[str, object]:
        if status not in _EXECUTION_STATUSES:
            raise ValueError(f"unknown execution status: {status}")
        current = self._require_current()
        if current.get("phase") != "task_instruction_published":
            raise RuntimeError("task execution cannot start before reset verification")
        current["execution_status"] = status
        if trial_root is not None:
            current["trial_root"] = str(Path(trial_root))
        if status == "running" and current["trial_root"]:
            recording_root = Path(current["trial_root"]) / "agent-workspace" / "runtime" / "frames"
            current["live_monitor"] = {
                "camera": "front_rgb",
                "recording_root": str(recording_root),
                "latest_image_url": "/live/front_rgb.png",
            }
        self._event("task_execution_status", status=status, trial_root=current["trial_root"])
        self._persist()
        return self.state

    def record_outcome(
        self, *, success: bool, evaluator: Mapping[str, object], tool_trace_ref: str = ""
    ) -> dict[str, object]:
        current = self._require_current()
        target = _target_from_dict(current["target_state"])
        outcome = RolloutOutcome(
            task_id=f"g{current['candidate_group']}-{current['placement_slot']}",
            status=RolloutStatus.SUCCESS if success else RolloutStatus.TASK_FAILURE,
            evaluator=dict(evaluator),
            observation_refs=(),
            tool_trace_ref=tool_trace_ref,
        )
        self.history.record(target, outcome)
        with self.history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"target_state": _jsonable(asdict(target)), "outcome": _jsonable(asdict(outcome))}) + "\n")
        self.state.setdefault("completed", []).append(
            {
                "candidate_group": current["candidate_group"],
                "placement_slot": current["placement_slot"],
                "success": success,
                "evaluator": dict(evaluator),
                "variant_path": current["variant_path"],
                "target_state": current["target_state"],
            }
        )
        self._event("rollout_completed", success=success, evaluator=dict(evaluator))
        self.state["current"] = None
        self._persist()
        return self.prepare_next()

    def _verify_variant(self, variant_path: Path, expected_changes: Mapping[str, object]) -> dict[str, object]:
        evidence = variant_path / "parameterization_applied.json"
        try:
            actual = json.loads(evidence.read_text(encoding="utf-8"))["changes"]
        except (OSError, ValueError, KeyError) as exc:
            return {"matched": False, "evidence_path": str(evidence), "reason": f"unreadable_reset_evidence: {exc}"}
        return {
            "matched": actual == expected_changes,
            "evidence_path": str(evidence),
            "expected_changes": expected_changes,
            "actual_changes": actual,
        }

    def _changes_from_target(self, target: TargetState) -> dict[str, object]:
        adaptation = json.loads((self.source_episode / "scene_adaptation.json").read_text())
        baseline = adaptation["objects"]["pen"]
        base_position = baseline["world_pose"]["position_m"]
        base_yaw = float(baseline["new_heading_rad"])
        pen = target.scene_parameters["pen"]
        position = pen["world_translation_m"]
        return {
            "pen": {
                "translation_m": [round(float(position[index]) - float(base_position[index]), 9) for index in range(3)],
                "rotation_deg": [0.0, 0.0, round(degrees(float(pen["yaw_rad"]) - base_yaw), 9)],
            }
        }

    def _load_history(self) -> None:
        if not self.history_path.exists():
            return
        for line in self.history_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            self.history.record(_target_from_dict(record["target_state"]), _outcome_from_dict(record["outcome"]))

    def _read_existing_state(self) -> dict[str, object] | None:
        if self.state_path.exists():
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            if state.get("schema_version") != STATE_SCHEMA:
                raise ValueError("unsupported Env-agent state schema")
            if state.get("source_episode") != str(self.source_episode):
                raise ValueError("state source episode differs from requested source")
            return state
        return None

    def _initialize_state(self) -> dict[str, object]:
        state = {
            "schema_version": STATE_SCHEMA,
            "source_episode": str(self.source_episode),
            "candidate_config": _jsonable(asdict(self.config)),
            "current": None,
            "completed": [],
            "events": [],
        }
        self.state = state
        self._event("runtime_initialized", candidate_count=self.config.candidate_count)
        self._persist()
        return state

    def _require_current(self) -> dict[str, object]:
        current = self.state.get("current")
        if not isinstance(current, dict):
            raise RuntimeError("no candidate is awaiting or running a rollout")
        return current

    def _event(self, kind: str, **details: object) -> None:
        self.state.setdefault("events", []).append({"time": time.time(), "kind": kind, **_jsonable(details)})
        self.state["events"] = self.state["events"][-300:]

    def _persist(self) -> None:
        self.state["updated_at"] = time.time()
        _atomic_json(self.state_path, self.state)


def _prepare_episode(source: Path, output: Path, changes: dict[str, object]) -> Path:
    changes_path = output.parent / f".{output.name}.changes.json"
    changes_path.write_text(json.dumps(changes), encoding="utf-8")
    try:
        environment = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES", ISAACSIM_ACCEPT_EULA="YES")
        result = subprocess.run(
            [sys.executable, "-m", "export.parameterize", "--episode", str(source), "--output", str(output), "--changes", str(changes_path)],
            cwd="/opt/zetta-rsr/code/Agentic-Embodied",
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        if result.returncode:
            raise RuntimeError(f"parameterize subprocess failed ({result.returncode}): {result.stdout[-2000:]}")
        return output
    finally:
        changes_path.unlink(missing_ok=True)


def _capture_preview(episode: Path, output_dir: Path) -> Path | None:
    """Capture the reset scene with the episode's calibrated front camera."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{episode.name}-front_rgb.png"
    environment = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES", ISAACSIM_ACCEPT_EULA="YES")
    result = subprocess.run(
        [sys.executable, "-m", "services.arx.env_preview", "--episode", str(episode), "--output", str(output)],
        cwd="/opt/zetta-rsr/code/rax",
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"scene preview subprocess failed ({result.returncode}): {result.stdout[-2000:]}")
    return output if output.is_file() else None


def _target_from_dict(value: Mapping[str, object]) -> TargetState:
    return TargetState(
        task_instruction=str(value["task_instruction"]),
        difficulty=str(value["difficulty"]),
        scene_parameters=value["scene_parameters"],
        acceptance=value["acceptance"],
        sampler_version=str(value["sampler_version"]),
    )


def _outcome_from_dict(value: Mapping[str, object]) -> RolloutOutcome:
    return RolloutOutcome(
        task_id=str(value["task_id"]),
        status=RolloutStatus(value["status"]),
        evaluator=value["evaluator"],
        observation_refs=tuple(value["observation_refs"]),
        tool_trace_ref=str(value["tool_trace_ref"]),
    )
