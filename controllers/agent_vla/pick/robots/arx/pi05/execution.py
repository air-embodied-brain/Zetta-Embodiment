"""Executor-private Pi0.5 state, conversion, and simulation timing configuration."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from robots.arx.gateway.contracts import StrictModel
from .control import CalibratedAdapter, ControlCalibration, finite_vector


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def timing_steps(policy_hz, command_hz, physics_dt):
    """Reject timing approximations; preserve the source physics interval."""
    values = np.asarray([policy_hz, command_hz, physics_dt], dtype=float)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("timing values must be finite and positive")
    ratios = [command_hz / policy_hz, 1 / (command_hz * physics_dt)]
    if any(abs(r - round(r)) > 1e-8 or round(r) < 1 for r in ratios):
        raise ValueError("physics/command intervals must divide the policy interval exactly")
    return tuple(round(r) for r in ratios)


class ExecutionConfig(StrictModel):
    schema_version: Literal['arx.pi05.execution.v1']
    # This integration deliberately supports simulator assumptions only. A future
    # reviewed profile must establish its own provenance; it cannot relabel this.
    mode: Literal['provisional_simulation']
    assumptions: list[str] = Field(min_length=1)
    scene_xml_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    mapping_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    task_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    simulator_files_sha256: dict[str, str]
    calibration: ControlCalibration
    auxiliary_sdk: list[float] = Field(min_length=3, max_length=3)
    policy_hz: Literal[20] = 20
    command_hz: Literal[60] = 60
    robot_profile_id: str | None = None
    measured_limit_tolerance: float = Field(default=1e-5, ge=0, le=1e-4)

    @model_validator(mode='after')
    def valid(self):
        if any(not value.strip() for value in self.assumptions):
            raise ValueError('assumptions must be explicit nonempty descriptions')
        return self


class PolicyExecution:
    def __init__(self, config, contract):
        self.config = ExecutionConfig.model_validate(config.model_dump())
        if contract.state_profile != config.calibration.state_profile:
            raise ValueError('backend and execution state profiles differ')
        self.contract = contract
        self.adapter = CalibratedAdapter(self.config.calibration)
        self.last_prediction = None
        self.output = None

    def environment_options(self, scene, mapping, task, backend):
        from robots.arx.contracts import load_task_manifest
        from robots.arx.mujoco_mapping import MujocoMapping
        c = self.config
        for path, digest in ((Path(scene)/'scene.xml', c.scene_xml_sha256),
                             (mapping, c.mapping_sha256), (task, c.task_sha256)):
            if sha256(path) != digest:
                raise ValueError(f'Pi0.5 execution input digest mismatch: {Path(path).name}')
        required = ['metadata.json'] + (['model.mjb', 'reset_state.npz'] if backend == 'mujoco'
                                        else ['isaacsim.json', 'scene.usd'])
        for name in required:
            if sha256(Path(scene)/name) != c.simulator_files_sha256.get(name):
                raise ValueError(f'Pi0.5 simulator input digest mismatch: {name}')
        for name,digest in c.simulator_files_sha256.items():
            if name.startswith('calibration_evidence/') or name == 'lift_calibration.json':
                path = (Path(scene)/name).resolve()
                if not path.is_relative_to(Path(scene).resolve()) or sha256(path) != digest:
                    raise ValueError(f'Pi0.5 calibration evidence digest mismatch: {name}')
        t = load_task_manifest(task, default_max_steps=240)
        ctl = t.control
        if (ctl.lock_left_arm or ctl.lock_right_arm or ctl.lock_right_gripper
                or ctl.zero_left_model_state or ctl.zero_right_model_state
                or ctl.model_left_gripper is not None or ctl.model_right_gripper is not None
                or any(ctl.gripper_command_offsets)):
            raise ValueError('Pi0.5 requires both arms and grippers without Cosmos state overrides/offsets')
        m = MujocoMapping.from_json(mapping)
        if not all(m.joint_names) or not all(m.actuator_names):
            raise ValueError('Pi0.5 requires fully articulated dual-arm mapping')
        if set(self.contract.camera_sources.values()) != {'front_rgb', 'left_rgb', 'right_rgb'}:
            raise ValueError('simulation execution requires available scene camera sources')
        return dict(policy_hz=c.policy_hz, command_hz=c.command_hz)

    def configure_environment(self, env):
        """Preserve legacy timing, with optional arm-only response scaling."""
        c = env.task.control
        ratio = 15 / self.config.policy_hz
        import os
        from robots.arx.arm_control import resolve_arm_control
        arm_control = resolve_arm_control(getattr(env, 'config', {}))
        speed = arm_control['response_speed']
        if not np.isfinite(speed) or speed <= 0:
            raise ValueError('ARX_ARM_RESPONSE_SPEED must be finite and positive')
        env.task = replace(env.task, control=replace(c,
            arm_filter_alpha=1-(1-c.arm_filter_alpha)**(ratio*speed),
            gripper_filter_alpha=1-(1-c.gripper_filter_alpha)**ratio,
            max_joint_step=c.max_joint_step*ratio*speed,
            max_gripper_step=c.max_gripper_step*ratio))
        if arm_control['direct_targets']:
            env.task = replace(env.task, control=replace(env.task.control,
                arm_filter_alpha=1., max_joint_step=0.))

    def command_state(self, state):
        """Allow float32 roundoff at physical stops, never a broad state clamp."""
        state = finite_vector(state, 14, 'measured state').copy()
        for i, channel in enumerate(self.config.calibration.state_channels):
            lo, hi = channel.command_limits
            clipped = np.clip(state[i], lo, hi)
            if abs(clipped-state[i]) > self.config.measured_limit_tolerance:
                raise ValueError(f'measured channel {i} outside configured limits')
            state[i] = clipped
        return state

    def model_state(self, state):
        return self.adapter.state(self.command_state(state),
                                  head_yaw_pitch_lift_sdk=self.config.auxiliary_sdk)

    def write_manifest(self, output):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        self.output = output
        (output/'pi05_execution.json').write_text(self.config.model_dump_json(indent=2)+'\n')
        (output/'pi05_backend.json').write_text(json.dumps(self.contract.__dict__, indent=2)+'\n')


def load_execution(contract):
    if not contract.execution_config:
        raise ValueError('Pi0.5 joint execution requires an explicit calibrated dual-arm execution configuration')
    if sha256(contract.execution_config) != contract.execution_config_sha256:
        raise ValueError('Pi0.5 execution configuration digest mismatch')
    config = ExecutionConfig.model_validate_json(Path(contract.execution_config).read_text())
    return PolicyExecution(config, contract)


class JointPredictor:
    """The planner receives joint chunks only; raw EEF output stays private."""
    def __init__(self, raw_predictor, execution):
        self.raw_predictor, self.execution = raw_predictor, execution

    def infer_raw(self, observation, *, rtc=None):
        """Run policy inference without binding actions to a possibly stale state."""
        return self.raw_predictor(observation, rtc=rtc)

    def convert_prediction(self, observation, prediction):
        execution = self.execution
        record = dict(metadata=prediction.metadata,
            inference_latency_s=prediction.roundtrip_sec,
            calibration_id=execution.config.calibration.calibration_id,
            mode=execution.config.mode, physical_actions=prediction.actions.tolist(),
            measured_state14=observation.state.tolist(), model_state17=observation.model_state.tolist())
        record['gripper_saturations'] = [dict(sample=i, side=side, raw_sdk=float(row[j]),
            sdk_for_simulator=float(np.clip(row[j], *arm.gripper.sdk_action_limits)))
            for i,row in enumerate(prediction.actions)
            for side,j,arm in (('left',7,execution.config.calibration.left),
                               ('right',15,execution.config.calibration.right))
            if arm.gripper.sdk_action_limits is not None
            and not arm.gripper.sdk_action_limits[0] <= row[j] <= arm.gripper.sdk_action_limits[1]]
        try:
            converted = execution.adapter.convert(prediction.actions,
                execution.command_state(observation.state), state_profile=observation.state_profile)
            record.update(status='converted', joint_actions=converted.tolist())
            return converted, prediction.actions.copy()
        except ValueError as exc:
            record.update(status='rejected', reason=str(exc))
            raise
        finally:
            execution.last_prediction = record
            if execution.output is not None:
                with (execution.output/'pi05_predictions.jsonl').open('a') as stream:
                    stream.write(json.dumps(record, allow_nan=False)+'\n')

    def predict_bundle(self, observation, *, rtc=None):
        return self.convert_prediction(observation, self.infer_raw(observation, rtc=rtc))

    def __call__(self, observation):
        return self.predict_bundle(observation)[0]
