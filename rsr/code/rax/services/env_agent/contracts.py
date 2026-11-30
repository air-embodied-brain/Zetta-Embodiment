"""Data-only contracts shared by Env agent, Robo agent, and host lifecycle code."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping


class DeploymentMode(str, Enum):
    SIMULATION = "simulation"
    REAL_ROBOT = "real_robot"


class RolloutStatus(str, Enum):
    SUCCESS = "success"
    TASK_FAILURE = "task_failure"
    INFRASTRUCTURE_FAILURE = "infrastructure_failure"
    ABORTED = "aborted"


class Recoverability(str, Enum):
    RECOVERABLE = "recoverable"
    NOT_RECOVERABLE = "not_recoverable"
    INCONCLUSIVE = "inconclusive"


class AdmissionState(str, Enum):
    READY_FOR_TASK = "ready_for_task"
    REMEDIAL_RESET = "remedial_reset"
    ENVIRONMENT_TERMINAL = "environment_terminal"
    INFRASTRUCTURE_INVALID = "infrastructure_invalid"


@dataclass(frozen=True, slots=True)
class TargetState:
    task_instruction: str
    difficulty: str
    scene_parameters: Mapping[str, Mapping[str, object]]
    acceptance: Mapping[str, object]
    sampler_version: str


@dataclass(frozen=True, slots=True)
class ResetBudget:
    max_tool_calls: int
    max_local_recovery_cycles: int
    deadline_s: int


@dataclass(frozen=True, slots=True)
class ResetContract:
    target_state: TargetState
    budget: ResetBudget
    allowed_tools: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RolloutOutcome:
    task_id: str
    status: RolloutStatus
    evaluator: Mapping[str, object]
    observation_refs: tuple[str, ...]
    tool_trace_ref: str


@dataclass(frozen=True, slots=True)
class RecoverabilityDecision:
    mode: DeploymentMode
    status: Recoverability
    reason_codes: tuple[str, ...]
    evidence_refs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ResetResult:
    completed: bool
    evidence_refs: tuple[str, ...]
    reason_codes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TargetVerification:
    matched: bool
    evidence_refs: tuple[str, ...]
    reason_codes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AdmissionDecision:
    state: AdmissionState
    target_state: TargetState
    reason_codes: tuple[str, ...]
