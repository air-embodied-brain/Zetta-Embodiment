#!/usr/bin/env python3
# Copyright (c) 2026 Zetta Contributors
"""Serve one frozen ARX episode with baseline or registered critics (OSMesa)."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import uuid
from dataclasses import dataclass
from pathlib import Path

from robots.arx.gateway.contracts import RuntimeLimits


@dataclass
class CoreFactory:
    scene: str
    mapping: str
    task: str
    contract: str
    output: str
    seed: int
    episode_id: str
    zeva_host: str
    zeva_port: int
    limits: dict
    calibration: str | None
    package: str | None = None
    critic_limits: dict | None = None
    privileged: bool = False
    inference_seed: int | None = None

    def __call__(self, cancelled, phase_changed):
        if os.environ.get("POURWATER_V3_DEBUG_STACK"):
            import faulthandler
            import signal
            faulthandler.register(signal.SIGUSR1, all_threads=True)
        from robots.arx.contracts import load_task_manifest
        from robots.arx.gateway.policy import Pi05Contract, load_policy_contract, make_predictor
        from robots.arx.gateway.backend import DirectBackend
        from robots.arx.gateway.journal import Journal
        from robots.arx.gateway.motion import Calibration, CommandKinematics
        from robots.arx.gateway.session_core import ArxSessionCore, BaselineMonitor
        from robots.arx.gateway.tools import (
            EefPlanner,
            GripperPlanner,
            default_registry,
        )
        from robots.arx.gateway.zeva import RtcZevaPlanner, ZevaPlanner
        from robots.arx.mujoco_mapping import MujocoMapping

        limits = RuntimeLimits.model_validate(self.limits)
        task, contract = (
            load_task_manifest(self.task, default_max_steps=240),
            load_policy_contract(self.contract),
        )
        if limits.max_steps > task.max_steps:
            raise ValueError("frozen gateway budget exceeds environment task budget")
        execution = None
        if isinstance(contract, Pi05Contract):
            from robots.arx.pi05.execution import load_execution
            execution = load_execution(contract)
            execution.environment_options(self.scene, self.mapping, self.task,
                                          os.environ.get('ARX_SIM_BACKEND', 'mujoco'))
            execution.write_manifest(self.output)
        predictor = make_predictor(
            host=self.zeva_host,
            port=self.zeva_port,
            contract=contract,
            task=task,
            timeout_s=limits.operation_timeout_s,
            inference_seed=self.inference_seed,
            execution=execution,
        )
        core = None
        if isinstance(contract, Pi05Contract) and contract.rtc_enabled:
            zeva = RtcZevaPlanner(predictor, lambda: core.policy_observation(),
                execution_steps=task.execution_steps, action_horizon=contract.action_horizon,
                rtc_training_max_delay=contract.rtc_training_max_delay)
        else:
            zeva = ZevaPlanner(predictor, lambda: core.policy_observation(),
                execution_steps=task.execution_steps, action_horizon=contract.action_horizon)
        eef = None
        if self.calibration:
            calibration = Calibration.model_validate_json(
                Path(self.calibration).read_text()
            )
            eef = EefPlanner(CommandKinematics(calibration), policy_hz=20 if execution else 15)
        critic = BaselineMonitor()
        bindings = ()
        package_sha256 = "baseline"
        reentry = None
        if self.package:
            from robots.arx.critics import ArxCriticRegistry, WorkerLimits

            if str(self.package).endswith(".json"):
                from zetta.evolution.jsonio import read_json, canonical_sha256
                from zetta.evolution.models import CandidateBundle
                from zetta.evolution.critic import TemporalCritic
                from robots.arx.gateway.contracts import Assessment, Proposal, RecoveryBinding
                bundle = CandidateBundle.from_dict(read_json(Path(self.package)))
                class BundleCritic:
                    sha256 = bundle.sha256
                    def __init__(self): self.temporal = TemporalCritic(bundle.critic_rules)
                    def reset(self, observation, images): self.temporal.reset()
                    def lifecycle(self, event): pass
                    def observe(self, observation, images):
                        events = []
                        for item in self.temporal.evaluate(observation, step_index=observation["step_index"]):
                            rule = next(r for r in bundle.critic_rules if r.rule_id == item["rule_id"])
                            events.append(Proposal(detector_id="bundle", failure_mode=rule.rule_id, rule_id=rule.rule_id, evidence_observation_ids=[observation["observation_id"]], reason_code=rule.rule_id, summary=rule.proposal))
                        return Assessment(critic_id="bundle", observation_id=observation["observation_id"], step_index=observation["step_index"], status="failure" if events else "clear", events=events)
                critic = BundleCritic()
                # ``max_recovery_steps`` is a physical-action budget, not a
                # count of declarative recovery steps.  A two-step plan such
                # A short declarative plan can require hundreds
                # of simulator actions.  Keep a generous bounded budget while
                # retaining the frozen global episode limit.
                bindings = tuple(
                    RecoveryBinding(
                        binding_id=r.recovery_id,
                        failure_modes=list(r.trigger_rule_ids),
                        skill_entrypoint="bundle",
                        allowed_tools=list(dict.fromkeys(s.tool for s in r.steps)),
                        max_recovery_steps=200,
                        max_agent_decisions=8,
                        monitor_policy="recovery_local",
                        reentry_policy_id=r.recovery_id,
                    )
                    for r in bundle.recovery_rules
                )
                package_sha256 = bundle.sha256
                reentry = None
            else:
                critics = ArxCriticRegistry(
                    limits=WorkerLimits.model_validate(self.critic_limits)
                )
                package = critics.register_package(self.package)
                if (
                    package.critic_manifest.evaluation_timeout_ms
                    > limits.critic_timeout_s * 1000
                ):
                    raise ValueError("critic timeout exceeds gateway barrier deadline")
                critics.preflight()
                critic = critics.freeze()
                bindings = package.bindings
                package_sha256 = package.sha256
                reentry = None
        native_gripper = None
        extra_tools = ()
        core_type, backend_type, backend_options = ArxSessionCore, DirectBackend, {}
        stage_path = os.environ.get("ARX_STAGE_LEARNING_SPEC")
        if stage_path:
            if self.package or os.environ.get("ARX_SIM_BACKEND") != "isaacsim" or execution is None:
                raise ValueError("stage learning requires baseline native Pi0.5 Isaac execution")
            from scripts.characterization.stage_records import load_spec
            from robots.arx.gateway.stage_backend import StageBackend
            from robots.arx.gateway.stage_exit import StagePlanner, StageSessionCore, stage_tool
            from robots.arx.gateway.stage_clearance import BoundedStageKinematics, ClearanceCheck, LearningGripperPlanner

            stage_spec = load_spec(stage_path)
            core_type, backend_type = StageSessionCore, StageBackend
            backend_options = {"stage_spec": stage_spec}
            extra_tools = (stage_tool(StagePlanner(zeva, lambda: core, stage_spec)),)
        if os.environ.get('ARX_ENABLE_NATIVE_STAGING') == '1':
            if os.environ.get('ARX_SIM_BACKEND') != 'isaacsim' or execution is None:
                raise ValueError('native staging requires an Isaac native execution calibration')
            from robots.arx.gateway.native_staging import NativeGripperPlanner
            planner_type = LearningGripperPlanner if stage_path else NativeGripperPlanner
            native_gripper = planner_type(
                lambda: core.backend.env, lambda kind, value: core._record(kind, value),
                arm_joint=stage_spec.arm_joint if stage_path else None,
                path_check=ClearanceCheck(stage_spec) if stage_path else None,
                solver_factory=BoundedStageKinematics if stage_path else CommandKinematics)
        registry = default_registry(
            zeva=zeva,
            extra_tools=extra_tools,
            native_gripper=native_gripper,
            eef=eef,
            reentry=reentry,
            gripper=GripperPlanner(
                MujocoMapping.from_json(self.mapping),
                command_offsets=task.control.gripper_command_offsets,
            ),
        )
        backend = backend_type(
            scene=self.scene, mapping=self.mapping, task=self.task, seed=self.seed,
            backend=os.environ.get("ARX_SIM_BACKEND", "mujoco").strip().lower(),
            policy_execution=execution,
            **backend_options,
        )
        v3 = os.environ.get("POURWATER_V3_PROTOCOL")
        if v3:
            if execution is None or not isinstance(zeva, RtcZevaPlanner) or self.package or stage_path:
                raise ValueError("PourWater v3 requires the canonical native RTC baseline contract")
            from robots.arx.gateway.heartbeat_v3 import V3Planner, V3Session, motion_registry
            from water_rules import PourWaterRules
            if os.environ.get("POURWATER_V3_SMOKE_FIXTURE"):
                from smoke_fixture import preposition
                preposition(backend, os.environ["POURWATER_V3_SMOKE_FIXTURE"])
            mapping = MujocoMapping.from_json(self.mapping)
            calibration = execution.config.calibration
            backend.env._pourwater_left_calibration = calibration.left.kinematics
            eef_planners = {arm: EefPlanner(CommandKinematics(getattr(calibration, arm).kinematics),
                              policy_hz=execution.config.policy_hz, arm=arm)
                            for arm in ("left","right")}
            grippers = {arm: GripperPlanner(mapping, command_offsets=task.control.gripper_command_offsets, arm=arm)
                        for arm in ("left","right")}
            planner = V3Planner(zeva, lambda: core, limits.operation_timeout_s,
                                lambda c: PourWaterRules(c, v3))
            registry = motion_registry(planner, eef_planners, grippers)
            core_type = V3Session
        core = core_type(
            episode_id=self.episode_id,
            backend=backend,
            registry=registry,
            journal=Journal(Path(self.output) / "journal.sqlite3"),
            output=Path(self.output),
            limits=limits,
            critic=critic,
            bindings=bindings,
            package_sha256=package_sha256,
            cancel_requested=cancelled,
            phase_changed=phase_changed,
            privileged=self.privileged,
        )
        return core


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "mapping", "task", "contract", "output", "runtime-config"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--calibration", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--package", type=Path, help="Sealed candidate directory; frozen before reset"
    )
    mode.add_argument("--bundle", type=Path, help="Structured CandidateBundle JSON")
    parser.add_argument("--critic-runtime-config", type=Path)
    mode.add_argument(
        "--baseline",
        action="store_true",
        help="Explicit no-intervention monitor",
    )
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--inference-seed", type=int)
    parser.add_argument("--privileged", action="store_true")
    parser.add_argument("--zeva-host", default="127.0.0.1")
    parser.add_argument("--zeva-port", default=5581, type=int)
    parser.add_argument(
        "--listen-host", default="127.0.0.1", choices=("127.0.0.1", "::1")
    )
    parser.add_argument("--listen-port", default=8091, type=int)
    parser.add_argument("--startup-timeout", type=float, help="Worker reset deadline in seconds")
    args = parser.parse_args()
    if args.startup_timeout is not None and not 0 < args.startup_timeout < float("inf"):
        parser.error("--startup-timeout must be finite and positive")
    if args.inference_seed is not None and not 0 <= args.inference_seed < 2**31:
        parser.error("--inference-seed must be in [0, 2**31)")
    limits = RuntimeLimits.model_validate_json(args.runtime_config.read_text())
    if args.package and not args.critic_runtime_config:
        parser.error("--package requires --critic-runtime-config")
    if args.bundle:
        args.package = args.bundle
    args.output.mkdir(parents=True, exist_ok=False)
    os.chmod(args.output, 0o700)
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    episode_id = uuid.uuid4().hex
    agent, harness = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
    credentials = args.output / "capabilities.json"
    with credentials.open("x") as stream:
        os.chmod(credentials, 0o600)
        json.dump(
            {
                "episode_id": episode_id,
                "agent_capability": agent,
                "harness_capability": harness,
            },
            stream,
        )
    factory = CoreFactory(
        str(args.scene),
        str(args.mapping),
        str(args.task),
        str(args.contract),
        str(args.output),
        args.seed,
        episode_id,
        args.zeva_host,
        args.zeva_port,
        limits.model_dump(),
        str(args.calibration) if args.calibration else None,
        str(args.package) if args.package else None,
        json.loads(args.critic_runtime_config.read_text())
        if args.critic_runtime_config
        else None,
        privileged=args.privileged,
        inference_seed=args.inference_seed,
    )
    import uvicorn

    from robots.arx.gateway.service import create_app
    from robots.arx.gateway.worker import EpisodeWorker

    worker = EpisodeWorker(
        factory=factory, output=args.output, episode_id=episode_id, limits=limits,
        startup_timeout_s=args.startup_timeout,
    )
    try:
        uvicorn.run(
            create_app(worker, agent_capability=agent, harness_capability=harness),
            host=args.listen_host,
            port=args.listen_port,
            access_log=False,
        )
    finally:
        worker.close()


if __name__ == "__main__":
    main()
