"""Versioned records for VLA v2. All distances and times use SI units."""
from typing import Literal

from pydantic import FiniteFloat, Field, model_validator

from robots.arx.gateway.contracts import StrictModel
from scripts.characterization.stage_records import StageSpec

Role = Literal["contact", "release"]
Vec3 = tuple[FiniteFloat, FiniteFloat, FiniteFloat]


class Pose(StrictModel):
    parent_frame: str = Field(min_length=1)
    child_frame: str = Field(min_length=1)
    position_m: Vec3
    quaternion_wxyz: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]

    @model_validator(mode="after")
    def validate_pose(self):
        if abs(sum(x*x for x in self.quaternion_wxyz) - 1) > 1e-5:
            raise ValueError("pose quaternion must have unit norm")
        if self.parent_frame == self.child_frame:
            raise ValueError("pose frames must be distinct")
        return self


class WindowRule(StrictModel):
    max_distance_m: FiniteFloat = Field(gt=0)
    min_approach_speed_m_s: FiniteFloat = Field(ge=0)
    max_approach_speed_m_s: FiniteFloat = Field(gt=0)
    debounce_steps: int = Field(ge=1)
    max_jaw_change_per_step: FiniteFloat = Field(gt=0)

    @model_validator(mode="after")
    def validate_speeds(self):
        if self.min_approach_speed_m_s >= self.max_approach_speed_m_s:
            raise ValueError("invalid approach speed band")
        return self


class HeartbeatSpec(StrictModel):
    schema_version: Literal["arx.vla.heartbeat.spec.v2"]
    task: StageSpec
    max_sample_gap_s: FiniteFloat = Field(gt=0)
    max_window_age_s: FiniteFloat = Field(gt=0)
    contact: WindowRule
    release: WindowRule


class Sample(StrictModel):
    step: int = Field(ge=0)
    observation_id: str = Field(min_length=1)
    time_s: FiniteFloat = Field(ge=0)
    source: Literal["simulator_journal", "simulator_gateway"]
    jaw_measured: FiniteFloat | None = None
    jaw_requested: FiniteFloat | None = None
    jaw_applied: FiniteFloat | None = None
    finger_contacts: tuple[bool, bool] | None = None
    contact_distance_m: FiniteFloat | None = Field(default=None, ge=0)
    release_tip_cup_m: Vec3 | None = None
    poses: tuple[Pose, ...] = ()
    tool_request_id: str | None = None


class StageEvidence(StrictModel):
    schema_version: Literal["arx.vla.heartbeat.evidence.v2"] = "arx.vla.heartbeat.evidence.v2"
    role: Role
    window_start: int | None = None
    selected: Sample | None = None
    onset: Sample | None = None
    outcome_step: int | None = None
    outcome: Literal["verified", "unknown", "not_reached"]
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_steps(self):
        if (self.window_start is None) != (self.selected is None):
            raise ValueError("window and selected observation must be supplied together")
        if self.selected is not None and self.window_start > self.selected.step:
            raise ValueError("selected observation precedes its window")
        if self.selected is not None and self.onset is not None and self.selected.step >= self.onset.step:
            raise ValueError("pre-stage must precede onset")
        if (self.outcome == "verified") != (self.outcome_step is not None):
            raise ValueError("verified outcomes require their committed step")
        return self

