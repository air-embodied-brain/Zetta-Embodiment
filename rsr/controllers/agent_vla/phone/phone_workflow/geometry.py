"""Add task-specific read-only signals to the native gateway journal."""
from dataclasses import replace

import numpy as np

from robots.arx.gateway.backend import DirectBackend
from scripts.characterization.stage_records import encode


class PhoneGeometryBackend(DirectBackend):
    def __init__(self, *, arm_base, **kwargs):
        self.arm_base = arm_base
        super().__init__(**kwargs)

    def _commit(self, observation, command, ended, private):
        commit = super()._commit(observation, command, ended, private)
        env = self.env
        arm_base = env._world_matrix(env._stage.GetPrimAtPath(self.arm_base), "right arm base").T
        velocities = np.asarray(env._objects.get_velocities())[0]
        geometry = {
            **commit.geometry,
            "right_arm_base": encode(arm_base),
            "finger_phone_contacts": list(env._contacts()),
            "phone_velocity": velocities.tolist(),
        }
        return replace(commit, geometry=geometry)
