"""Versioned API input contracts; observations and proposals are untrusted data."""
from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

class ProjectSpec(StrictModel):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")
    dataset: str
    seed_bundle: str
    observations: str | None = None
    world_observations: str | None = None
    episode_ids: list[int] = Field(min_length=1)
    export_episode_ids: list[int] = Field(default_factory=lambda: list(range(10)))
    backend: Literal["portable_mujoco", "pickup_locked"] = "pickup_locked"
    environment_parameters: dict[str, float] = Field(default_factory=dict)
    locked_body_prefixes: list[str] = Field(default_factory=lambda: ["left_", "right_"])
    photometric_objective: Literal["whole_frame", "foreground_balanced"] = "whole_frame"
    camera_proposals: bool = False
    instruction: str = "Reconstruct and refine the shared physical scene."
    @model_validator(mode="after")
    def consistent_episodes(self):
        if len(set(self.episode_ids)) != len(self.episode_ids) or min(self.episode_ids) < 0:
            raise ValueError("Unique nonnegative episode IDs required")
        if not set(self.export_episode_ids) <= set(self.episode_ids):
            raise ValueError("Export episodes must belong to the input cohort")
        if not {"left_", "right_"} <= set(self.locked_body_prefixes):
            raise ValueError("Both robot body prefixes must remain locked")
        if self.camera_proposals:
            raise ValueError("Camera proposals are disabled for the locked pickup adapter")
        return self

class RefinementRequest(StrictModel):
    rounds: int = Field(default=1, ge=0, le=1000)
    provider: Literal["coordinate", "api", "inbox"] = "coordinate"
    phase: Literal["automatic", "physics", "appearance"] = "automatic"
    stages: list[Literal["lighting", "label_geometry", "render_quality", "static_background", "surface_albedo"]] = Field(default_factory=list, max_length=5)
    render_videos: bool = True
    full_gate: bool = True
    @model_validator(mode="after")
    def require_gate(self):
        if len(set(self.stages)) != len(self.stages):
            raise ValueError("Stages must be unique; start another job for another iteration")
        if self.rounds == 0 and not self.stages:
            raise ValueError("At least one proposal round or fitting stage is required")
        if not self.full_gate:
            raise ValueError("A refinement job must run the complete episode gate")
        return self

class Proposal(StrictModel):
    base_revision: str
    rationale: str = Field(min_length=10)
    evidence: list[str] = Field(min_length=1)
    parameters: dict[str, float] = Field(min_length=1)
    scope: Literal["shared_objects", "appearance", "camera"] = "shared_objects"
    artifact_bundle: str | None = None

class SceneLink(StrictModel):
    id: str
    parent: str | None
    geometry: list[dict]
    texture: list[dict]
    physics: dict
    locked: bool

class LibraryRefinementRequest(StrictModel):
    dataset: str
    photometric_objective: Literal["whole_frame", "foreground_balanced"] | None = None
    name: str | None = Field(default=None,pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")
    episode_ids: list[int] | None = None
    export_episode_ids: list[int] | None = None
    environment_parameters: dict[str,float] = Field(default_factory=dict)
    refinement: RefinementRequest = Field(default_factory=RefinementRequest)
