# Copyright (c) 2026 Zetta Contributors
"""Direct binding; private data never becomes a public observation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from .public import CAMERAS


@dataclass(frozen=True)
class PolicyObservation:
    images: dict[str, np.ndarray]
    state: np.ndarray
    # Full model-native state, supplied only by an explicit calibration provider.
    model_state: np.ndarray | None = None
    state_profile: str | None = None


@dataclass(frozen=True)
class PrivilegedObservation:
    """Bounded, trusted simulator projection for explicitly privileged runs."""

    schema_version: str
    selected: dict[str, Any]
    interaction: dict[str, Any]
    contact_summary: dict[str, Any]
    joint_summary: dict[str, Any]
    simulation: dict[str, Any]


@dataclass(frozen=True)
class StepCommit:
    policy: PolicyObservation
    command: np.ndarray
    simulation_time_s: float
    environment_ended: bool
    private_evaluation: dict[str, Any]
    privileged: PrivilegedObservation | None = None
    geometry: dict[str, Any] | None = None


class Backend(Protocol):
    def reset(self) -> StepCommit: ...
    def step(self, raw_target: np.ndarray) -> StepCommit: ...
    def close(self) -> None: ...


class DirectBackend:
    """Construct this only inside the episode executor process.

    ``backend`` is deliberately an executor-local switch.  The gateway wire
    contract remains identical for every simulator.
    """

    def __init__(self, *, scene, mapping, task, seed, backend="mujoco", policy_execution=None):
        self.policy_execution = policy_execution
        if backend == "isaacsim":
            from robots.arx.isaacsim_environment import ArxIsaacSimEnv
            env_class = ArxIsaacSimEnv
        elif backend == "mujoco":
            from robots.arx.environment import ArxMujocoEnv
            env_class = ArxMujocoEnv
        else:
            raise ValueError(f"unsupported ARX simulator backend: {backend!r}")

        options = {} if policy_execution is None else policy_execution.environment_options(scene, mapping, task, backend)
        self.env = env_class(
            prepared_scene_bundle=str(scene),
            mapping_path=str(mapping),
            task_manifest=str(task),
            camera_names={name: name for name in CAMERAS},
            **options,
        )
        if policy_execution is not None:
            policy_execution.configure_environment(self.env)
        self.seed = seed

    def _commit(self, observation, command, ended, private):
        privileged = self.env.privileged_observation() if hasattr(self.env, "privileged_observation") else None
        extra_images = observation.get("policy_images", {})
        if set(extra_images) & set(CAMERAS):
            raise ValueError("private policy images cannot replace public camera sources")
        native = observation.get("policy_model_state")
        profile = observation.get("policy_state_profile")
        execution = getattr(self, "policy_execution", None)
        if execution is not None:
            native = execution.model_state(observation["state"])
            profile = execution.config.calibration.state_profile
        return StepCommit(
            PolicyObservation(
                {**{k: observation[k].copy() for k in CAMERAS},
                 **{k: v.copy() for k, v in extra_images.items()}},
                observation["state"].copy(),
                None if native is None else np.asarray(native, dtype=np.float32).copy(),
                profile,
            ),
            np.asarray(command, dtype=np.float32).copy(),
            float(self.env.data.time),
            ended,
            private,
            privileged,
            self.env.physics_diagnostics() if hasattr(self.env, "physics_diagnostics") else None,
        )

    def reset(self):
        observation, info = self.env.reset(seed=self.seed)
        start = np.asarray(self.env.task.start_state, dtype=np.float32)
        if not np.allclose(observation["state"], start, atol=1e-5, rtol=0):
            raise ValueError(f"unsupported reset: configured command invariant failed actual={observation['state'].tolist()} expected={start.tolist()}")
        return self._commit(observation, start, False, info)

    def step(self, raw_target):
        before = float(self.env.data.time)
        observation, reward, terminated, truncated, info = self.env.step(raw_target)
        execution = getattr(self, 'policy_execution', None)
        if execution is not None and abs(float(self.env.data.time)-before-1/execution.config.policy_hz) > 1e-8:
            raise RuntimeError('Pi0.5 simulator step did not advance exactly 50 ms')
        return self._commit(
            observation,
            info["processed_action"],
            bool(terminated or truncated),
            {
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
                **info,
            },
        )

    def close(self):
        self.env.close()

    def shutdown_runtime(self):
        shutdown = getattr(self.env, "shutdown_runtime", None)
        if shutdown is not None:
            shutdown()
