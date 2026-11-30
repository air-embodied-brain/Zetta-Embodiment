"""Serve the explicitly opted-in PickUpPen heartbeat v2 Isaac gateway."""
import argparse
from dataclasses import dataclass
from importlib import import_module
import json
import os
from pathlib import Path
import secrets
import uuid

from robots.arx.gateway.contracts import RuntimeLimits


@dataclass
class HeartbeatCoreFactory:
    scene: Path
    mapping: Path
    task: Path
    contract: Path
    output: Path
    seed: int
    episode_id: str
    zeva_host: str
    zeva_port: int
    limits: RuntimeLimits
    inference_seed: int | None
    spec_path: Path | None
    mode: str
    rule: Path | None
    prestage_critic: str | None = None

    def __call__(self, cancelled, phase_changed):
        from robots.arx.contracts import load_task_manifest
        from robots.arx.gateway.heartbeat import HeartbeatPlanner, HeartbeatSessionCore, heartbeat_motion_registry
        from robots.arx.gateway.journal import Journal
        from robots.arx.gateway.policy import Pi05Contract, load_policy_contract, make_predictor
        from robots.arx.gateway.session_core import BaselineMonitor
        from robots.arx.gateway.stage_backend import StageBackend
        from robots.arx.gateway.tools import EefPlanner, GripperPlanner
        from robots.arx.gateway.zeva import RtcZevaPlanner
        from robots.arx.mujoco_mapping import MujocoMapping
        from robots.arx.pi05.execution import load_execution
        from scripts.characterization.heartbeat_records import HeartbeatSpec

        task = load_task_manifest(self.task, default_max_steps=240)
        contract = load_policy_contract(self.contract)
        if not isinstance(contract, Pi05Contract) or not contract.rtc_enabled:
            raise ValueError("heartbeat v2 requires the native Pi0.5 RTC contract")
        if self.limits.max_steps > task.max_steps:
            raise ValueError("frozen gateway budget exceeds environment task budget")
        spec = (HeartbeatSpec.model_validate_json(self.spec_path.read_bytes())
                if self.spec_path is not None else None)
        execution = load_execution(contract)
        execution.environment_options(self.scene, self.mapping, self.task, "isaacsim")
        execution.write_manifest(self.output)
        predictor = make_predictor(host=self.zeva_host, port=self.zeva_port, contract=contract,
            task=task, timeout_s=self.limits.operation_timeout_s, inference_seed=self.inference_seed,
            execution=execution)
        zeva = RtcZevaPlanner(predictor, lambda: core.policy_observation(),
            execution_steps=task.execution_steps, action_horizon=contract.action_horizon,
            rtc_training_max_delay=contract.rtc_training_max_delay)
        critic = None
        if self.prestage_critic is not None:
            module, _, name = self.prestage_critic.partition(":")
            critic = getattr(import_module(module), name)()
        if os.environ.get("ARX_HEARTBEAT_EXPERIMENT_V3") == "1":
            if self.mode != "critic" or critic is None:
                raise ValueError("v3 requires a local critic factory")
            from robots.arx.gateway.heartbeat_v3 import V3Planner, V3Session, motion_registry
            planner_class = V3Planner
            if task.success["evaluator"] == "wipe_ink_progress_v1":
                from wipe_workflow.wipe_v3 import WipeV3Planner
                planner_class = WipeV3Planner
            planner = planner_class(zeva, lambda: core, spec, self.limits.operation_timeout_s, critic)
            session_class, registry_factory = V3Session, motion_registry
        else:
            planner = HeartbeatPlanner(zeva, lambda: core, spec, self.mode,
                                       self.limits.operation_timeout_s, prestage_critic=critic)
            session_class, registry_factory = HeartbeatSessionCore, heartbeat_motion_registry
        if self.rule is not None:
            from robots.arx.gateway.heartbeat_correction import CorrectionPlanner
            planner.correction = CorrectionPlanner(planner, self.rule, self.spec_path)
        from robots.arx.gateway.motion import CommandKinematics
        registry = registry_factory(planner,
            EefPlanner(CommandKinematics(execution.config.calibration.right.kinematics),
                       policy_hz=execution.config.policy_hz),
            GripperPlanner(MujocoMapping.from_json(self.mapping),
                                  command_offsets=task.control.gripper_command_offsets))
        backend_options = dict(scene=self.scene, mapping=self.mapping, task=self.task,
                               seed=self.seed, backend="isaacsim", policy_execution=execution)
        if spec is not None:
            backend = StageBackend(**backend_options, stage_spec=spec.task)
        elif task.success["evaluator"] == "wipe_ink_progress_v1":
            from robots.arx.gateway.backend import DirectBackend
            backend = DirectBackend(**backend_options)
        else:
            raise ValueError("a task without the pen stage spec needs a supported geometry binding")
        core = session_class(episode_id=self.episode_id, backend=backend, registry=registry,
            journal=Journal(self.output / "journal.sqlite3"), output=self.output, limits=self.limits,
            critic=BaselineMonitor(), cancel_requested=cancelled, phase_changed=phase_changed)
        return core


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "mapping", "task", "contract", "output", "runtime-config"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--baseline", action="store_true", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--inference-seed", type=int)
    parser.add_argument("--startup-timeout", required=True, type=float)
    parser.add_argument("--zeva-host", default="127.0.0.1")
    parser.add_argument("--zeva-port", type=int, required=True)
    parser.add_argument("--listen-host", choices=("127.0.0.1", "::1"), required=True)
    parser.add_argument("--listen-port", type=int, required=True)
    args = parser.parse_args()
    mode = os.environ.get("ARX_HEARTBEAT_V2_MODE")
    spec = os.environ.get("ARX_HEARTBEAT_V2_SPEC")
    rule = os.environ.get("ARX_HEARTBEAT_V2_RULE")
    critic = os.environ.get("ARX_HEARTBEAT_V2_CRITIC")
    if (os.environ.get("ARX_SIM_BACKEND") != "isaacsim" or (not spec and mode != "critic")
            or mode not in {"shadow", "handoff", "correct", "critic"}
            or (mode == "correct") != bool(rule) or (mode == "critic") != bool(critic)):
        parser.error("heartbeat v2 requires Isaac, a spec, and explicit mode with its matching rule or critic")
    if not 0 < args.startup_timeout < float("inf"):
        parser.error("startup timeout must be finite and positive")
    if args.inference_seed is not None and not 0 <= args.inference_seed < 2**31:
        parser.error("inference seed must be in [0, 2**31)")

    import uvicorn
    from robots.arx.gateway.service import create_app
    from robots.arx.gateway.worker import EpisodeWorker

    limits = RuntimeLimits.model_validate_json(args.runtime_config.read_bytes())
    args.output.mkdir(parents=True, mode=0o700, exist_ok=False)
    episode_id = uuid.uuid4().hex
    agent, harness = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
    credentials = args.output / "capabilities.json"
    with credentials.open("x") as stream:
        credentials.chmod(0o600)
        json.dump({"episode_id": episode_id, "agent_capability": agent, "harness_capability": harness}, stream)
    factory = HeartbeatCoreFactory(
        args.scene, args.mapping, args.task, args.contract, args.output, args.seed,
        episode_id, args.zeva_host, args.zeva_port, limits, args.inference_seed,
        Path(spec) if spec else None, mode, Path(rule) if rule else None, critic)
    worker = EpisodeWorker(factory=factory, output=args.output, episode_id=episode_id, limits=limits,
                           startup_timeout_s=args.startup_timeout)
    try:
        uvicorn.run(create_app(worker, agent_capability=agent, harness_capability=harness),
                    host=args.listen_host, port=args.listen_port, access_log=False)
    finally:
        worker.close()


if __name__ == "__main__":
    main()

