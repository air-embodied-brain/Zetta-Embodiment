"""Dependency-inversion ports; concrete adapters belong outside this module."""

from __future__ import annotations

from typing import Protocol

from .contracts import ResetContract, ResetResult, TargetState, TargetVerification


class RoboResetPort(Protocol):
    def request_reset(self, contract: ResetContract) -> ResetResult:
        """Request one bounded physical reset from the Robo agent."""


class SimulatorResetPort(Protocol):
    def reset_to_target(self, target_state: TargetState) -> ResetResult:
        """Reset a host-owned simulator episode to a target state."""


class TargetVerifierPort(Protocol):
    def verify_target(self, target_state: TargetState) -> TargetVerification:
        """Return independent verification evidence for a target state."""
