"""Synchronous lifecycle dispatcher for one target-state reset attempt."""

from __future__ import annotations

from .contracts import (
    AdmissionDecision,
    AdmissionState,
    DeploymentMode,
    Recoverability,
    RecoverabilityDecision,
    ResetBudget,
    ResetContract,
    TargetState,
)
from .ports import RoboResetPort, SimulatorResetPort, TargetVerifierPort


class EnvEngine:
    """Connect recoverability, reset ports, and independent target verification."""

    def __init__(
        self,
        mode: DeploymentMode,
        robo_reset: RoboResetPort,
        simulator_reset: SimulatorResetPort,
        target_verifier: TargetVerifierPort,
    ) -> None:
        self.mode = mode
        self.robo_reset = robo_reset
        self.simulator_reset = simulator_reset
        self.target_verifier = target_verifier

    def dispatch_reset(
        self,
        target_state: TargetState,
        recoverability: RecoverabilityDecision,
        budget: ResetBudget,
        allowed_tools: tuple[str, ...],
    ) -> AdmissionDecision:
        if recoverability.mode is not self.mode:
            raise ValueError("recoverability decision mode does not match engine mode")
        if recoverability.status is not Recoverability.RECOVERABLE:
            return self._unrecoverable(target_state, recoverability.reason_codes)

        reset = self.robo_reset.request_reset(
            ResetContract(target_state, budget, allowed_tools)
        )
        if reset.completed:
            verification = self.target_verifier.verify_target(target_state)
            if verification.matched:
                return AdmissionDecision(AdmissionState.READY_FOR_TASK, target_state, ())
            reasons = reset.reason_codes + verification.reason_codes
        else:
            reasons = reset.reason_codes

        if self.mode is DeploymentMode.SIMULATION:
            return self._simulator_fallback(target_state, reasons)
        return AdmissionDecision(AdmissionState.REMEDIAL_RESET, target_state, reasons)

    def _unrecoverable(
        self, target_state: TargetState, reason_codes: tuple[str, ...]
    ) -> AdmissionDecision:
        if self.mode is DeploymentMode.SIMULATION:
            return self._simulator_fallback(target_state, reason_codes)
        return AdmissionDecision(AdmissionState.ENVIRONMENT_TERMINAL, target_state, reason_codes)

    def _simulator_fallback(
        self, target_state: TargetState, reason_codes: tuple[str, ...]
    ) -> AdmissionDecision:
        reset = self.simulator_reset.reset_to_target(target_state)
        if not reset.completed:
            return AdmissionDecision(
                AdmissionState.INFRASTRUCTURE_INVALID,
                target_state,
                reason_codes + reset.reason_codes,
            )
        verification = self.target_verifier.verify_target(target_state)
        if verification.matched:
            return AdmissionDecision(AdmissionState.READY_FOR_TASK, target_state, ())
        return AdmissionDecision(
            AdmissionState.INFRASTRUCTURE_INVALID,
            target_state,
            reason_codes + reset.reason_codes + verification.reason_codes,
        )
