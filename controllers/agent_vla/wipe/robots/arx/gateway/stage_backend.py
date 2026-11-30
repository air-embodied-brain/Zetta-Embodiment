"""Private observations for the opt-in native PickUpPen stage workflow."""
from dataclasses import replace
import os

import numpy as np

from robots.arx.gateway.backend import DirectBackend
from scripts.characterization.stage_records import encode


class StageBackend(DirectBackend):
    def __init__(self, *, stage_spec, **kwargs):
        self.stage_spec = stage_spec
        super().__init__(**kwargs)
        self._validate_binding()

    def _validate_binding(self):
        from pxr import UsdGeom, UsdPhysics
        spec, env = self.stage_spec, self.env
        joint = UsdPhysics.Joint.Get(env._stage, spec.arm_joint)
        if (not joint or list(map(str, joint.GetBody0Rel().GetTargets())) != [spec.arm_base]
                or env.config["joint_names"][7] != spec.arm_joint.rsplit("/", 1)[1]
                or env.config["gripper_reference_prim"] != spec.wrist
                or env.config["task_object_prims"].get(spec.pen) != env.config["target_prim"]
                or spec.rack not in env.config["task_object_prims"]
                or abs(UsdGeom.GetStageMetersPerUnit(env._stage) - 1) > 1e-9
                or UsdGeom.GetStageUpAxis(env._stage) != "Z"):
            raise ValueError("invalid staged PickUpPen scene binding")

    def reset(self):
        commit = super().reset()
        if os.environ.get("ARX_STAGE_LEARNING_JOB"):
            env = self.env
            actual = commit.geometry["task_objects"]
            for name in (self.stage_spec.pen, self.stage_spec.rack):
                prim = env.config["task_object_prims"][name]
                initial = env.config["initial_object_poses"][prim]["position"]
                displacement = np.linalg.norm(np.asarray(actual[name]["position_m"]) - initial)
                if displacement > .02:
                    raise ValueError(f"staged reset did not settle near its authored {name} pose")
        return commit

    def _commit(self, observation, command, ended, private):
        commit = super()._commit(observation, command, ended, private)
        env = self.env
        base = env._world_matrix(env._stage.GetPrimAtPath(self.stage_spec.arm_base), "right arm base").T
        geometry = {**commit.geometry, "stage_arm_base": encode(base),
                    "stage_pen_finger_contacts": list(env._contacts())}
        return replace(commit, geometry=geometry)
