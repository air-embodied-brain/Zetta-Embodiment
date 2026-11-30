"""History-aware target sampling for the portable pen-room task.

This module only constructs Env-agent targets.  It deliberately has no Isaac
or robot-control dependency: a simulator/robot adapter interprets the target
later through the existing reset ports.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from math import ceil, cos, pi, sin
from pathlib import Path

from .contracts import RolloutOutcome, RolloutStatus, TargetState


@dataclass(frozen=True, slots=True)
class AttemptRecord:
    """One target issued by Env agent and the rollout that followed it."""

    target_state: TargetState
    outcome: RolloutOutcome


class PlacementHistory:
    """Append-only, in-memory record used by the target sampler."""

    def __init__(self) -> None:
        self._records: list[AttemptRecord] = []

    def record(self, target_state: TargetState, outcome: RolloutOutcome) -> None:
        self._records.append(AttemptRecord(target_state, outcome))

    def attempts_for(self, placement_slot: str) -> int:
        return sum(
            record.target_state.scene_parameters.get("pen", {}).get("placement_slot")
            == placement_slot
            for record in self._records
        )

    def records_for_group(self, candidate_group: int) -> tuple[AttemptRecord, ...]:
        return tuple(
            record
            for record in self._records
            if record.target_state.acceptance.get("candidate_group", 0) == candidate_group
        )


@dataclass(frozen=True, slots=True)
class _PlacementSlot:
    identifier: str
    offset_xy_m: tuple[float, float]
    yaw_offset_rad: float


@dataclass(frozen=True, slots=True)
class _CandidateGroup:
    index: int
    slots: tuple[_PlacementSlot, ...]
    center_position_m: tuple[float, float, float]
    center_yaw_rad: float
    difficulty: str
    curriculum_mode: str


@dataclass(frozen=True, slots=True)
class CandidateGroupConfig:
    """Curriculum hyperparameters for one pen-room candidate group."""

    candidate_count: int = 5
    baseline_radius_m: float = 0.06
    exploration_radius_m: float = 0.10
    repair_radius_m: float = 0.02
    exploration_success_fraction: float = 0.60

    def __post_init__(self) -> None:
        if self.candidate_count < 1:
            raise ValueError("candidate_count must be positive")
        if not 0 < self.exploration_success_fraction <= 1:
            raise ValueError("exploration_success_fraction must be in (0, 1]")


class PenRoomTargetSampler:
    """Generate diverse pen initial states from a recorded pen-room run."""

    _DEFAULT_SLOTS = (
        _PlacementSlot("A", (0.00, 0.00), 0.00),
        _PlacementSlot("B", (0.06, 0.00), 0.10),
        _PlacementSlot("C", (0.00, 0.06), -0.10),
        _PlacementSlot("D", (-0.06, 0.00), 0.20),
        _PlacementSlot("E", (0.00, -0.06), -0.20),
    )

    def __init__(
        self,
        instruction: str,
        pen_prim: str,
        rack_prim: str,
        pen_world_position_m: tuple[float, float, float],
        pen_yaw_rad: float,
        rack_world_position_m: tuple[float, float, float],
        config: CandidateGroupConfig | None = None,
    ) -> None:
        self._instruction = instruction
        self._pen_prim = pen_prim
        self._rack_prim = rack_prim
        self._pen_world_position_m = pen_world_position_m
        self._pen_yaw_rad = pen_yaw_rad
        self._rack_world_position_m = rack_world_position_m
        self._config = config or CandidateGroupConfig()
        self._base_slots = self._make_baseline_slots()

    @classmethod
    def from_run_directory(
        cls, run_directory: Path, config: CandidateGroupConfig | None = None
    ) -> "PenRoomTargetSampler":
        episode = run_directory / "episode_000000"
        task = episode / "task.yaml"
        parameterization = _load_json(episode / "parameterization.json")
        adaptation = _load_json(episode / "scene_adaptation.json")

        objects = parameterization["objects"]
        if set(objects["pen"]["translate_axes"]) != {"x", "y"}:
            raise ValueError("pen room must permit x/y pen translation")
        if "z" not in objects["pen"]["rotate_axes"]:
            raise ValueError("pen room must permit z-axis pen rotation")

        scene_objects = adaptation["objects"]
        pen = scene_objects["pen"]
        rack = scene_objects["pen_rack"]
        return cls(
            instruction=_read_yaml_scalar(task, "instruction"),
            pen_prim=objects["pen"]["prim_paths"][0],
            rack_prim=objects["pen_rack"]["prim_paths"][0],
            pen_world_position_m=tuple(pen["world_pose"]["position_m"]),
            pen_yaw_rad=float(pen["new_heading_rad"]),
            rack_world_position_m=tuple(rack["world_pose"]["position_m"]),
            config=config,
        )

    def sample_next(self, history: PlacementHistory) -> TargetState:
        group = self._build_active_group(history)
        slot = min(group.slots, key=lambda candidate: history.attempts_for(candidate.identifier))
        return self._target_for_slot(group, slot)

    def sample_group(self, history: PlacementHistory) -> tuple[TargetState, ...]:
        """Expose every planned target in the active group for monitoring."""
        group = self._build_active_group(history)
        return tuple(self._target_for_slot(group, slot) for slot in group.slots)

    def _target_for_slot(self, group: _CandidateGroup, slot: _PlacementSlot) -> TargetState:
        x, y, z = group.center_position_m
        dx, dy = slot.offset_xy_m
        return TargetState(
            task_instruction=self._instruction,
            difficulty=group.difficulty,
            scene_parameters={
                "pen": {
                    "prim_path": self._pen_prim,
                    "placement_slot": slot.identifier,
                    "world_translation_m": (x + dx, y + dy, z),
                    "yaw_rad": group.center_yaw_rad + slot.yaw_offset_rad,
                },
                "pen_rack": {
                    "prim_path": self._rack_prim,
                    "world_translation_m": self._rack_world_position_m,
                },
            },
            acceptance={
                "evaluator": "pen_rack_progress_v1",
                "placement_slot": slot.identifier,
                "candidate_group": group.index,
                "curriculum_mode": group.curriculum_mode,
            },
            sampler_version="pen_room_history_v2",
        )

    def _build_active_group(self, history: PlacementHistory) -> _CandidateGroup:
        group_index = 0
        while len(history.records_for_group(group_index)) >= self._config.candidate_count:
            group_index += 1
        if group_index == 0:
            return _CandidateGroup(
                index=0,
                slots=self._base_slots,
                center_position_m=self._pen_world_position_m,
                center_yaw_rad=self._pen_yaw_rad,
                difficulty="d0",
                curriculum_mode="baseline_coverage",
            )
        return self._design_followup_group(group_index, history.records_for_group(group_index - 1))

    def _design_followup_group(
        self, group_index: int, previous_group: tuple[AttemptRecord, ...]
    ) -> _CandidateGroup:
        successful = tuple(
            record
            for record in previous_group
            if record.outcome.status is RolloutStatus.SUCCESS
            and record.outcome.evaluator.get("success", True) is not False
        )
        if len(successful) >= ceil(
            self._config.candidate_count * self._config.exploration_success_fraction
        ):
            anchors = successful
            radius_m, yaw_radius_rad = self._config.exploration_radius_m, 0.30
            difficulty, mode = "d1_explore", "expand_after_success"
        else:
            anchors = tuple(record for record in previous_group if record not in successful)
            radius_m, yaw_radius_rad = self._config.repair_radius_m, 0.05
            difficulty, mode = "d0_repair", "repair_after_failure"

        center_position_m, center_yaw_rad = _mean_pen_pose(anchors)
        slots = self._make_slots(f"G{group_index}_", radius_m, yaw_radius_rad)
        return _CandidateGroup(
            index=group_index,
            slots=slots,
            center_position_m=center_position_m,
            center_yaw_rad=center_yaw_rad,
            difficulty=difficulty,
            curriculum_mode=mode,
        )

    def _make_baseline_slots(self) -> tuple[_PlacementSlot, ...]:
        if self._config.candidate_count == len(self._DEFAULT_SLOTS):
            return self._DEFAULT_SLOTS
        return self._make_slots("", self._config.baseline_radius_m, 0.10)

    def _make_slots(
        self, identifier_prefix: str, radius_m: float, yaw_radius_rad: float
    ) -> tuple[_PlacementSlot, ...]:
        directions = _candidate_directions(self._config.candidate_count)
        denominator = max(1, self._config.candidate_count - 1)
        return tuple(
            _PlacementSlot(
                identifier=f"{identifier_prefix}{_slot_label(index)}",
                offset_xy_m=(direction[0] * radius_m, direction[1] * radius_m),
                yaw_offset_rad=(index - (self._config.candidate_count - 1) / 2)
                * yaw_radius_rad
                / denominator,
            )
            for index, direction in enumerate(directions)
        )


def _load_json(path: Path) -> dict[str, object]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _read_yaml_scalar(path: Path, key: str) -> str:
    content = path.read_text(encoding="utf-8")
    try:
        value = json.loads(content)[key]
    except json.JSONDecodeError:
        value = None
    if isinstance(value, str):
        return value

    prefix = f"{key}:"
    for line in content.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(prefix):
            return stripped.removeprefix(prefix).strip().strip('"')
    raise ValueError(f"missing {key!r} in {path}")


def _mean_pen_pose(records: tuple[AttemptRecord, ...]) -> tuple[tuple[float, float, float], float]:
    if not records:
        raise ValueError("cannot design a follow-up candidate group without attempts")
    positions = [record.target_state.scene_parameters["pen"]["world_translation_m"] for record in records]
    yaws = [record.target_state.scene_parameters["pen"]["yaw_rad"] for record in records]
    count = len(records)
    return (
        tuple(sum(position[axis] for position in positions) / count for axis in range(3)),
        sum(yaws) / count,
    )


def _candidate_directions(candidate_count: int) -> tuple[tuple[float, float], ...]:
    if candidate_count == 1:
        return ((0.0, 0.0),)
    return ((0.0, 0.0),) + tuple(
        (
            cos(2 * pi * index / (candidate_count - 1)),
            sin(2 * pi * index / (candidate_count - 1)),
        )
        for index in range(candidate_count - 1)
    )


def _slot_label(index: int) -> str:
    if index < 26:
        return chr(ord("A") + index)
    return f"S{index + 1}"
