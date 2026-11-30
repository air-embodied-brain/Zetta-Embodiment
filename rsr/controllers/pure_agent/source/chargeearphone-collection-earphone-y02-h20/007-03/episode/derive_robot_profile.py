"""Derive a current robot profile from the batch reset and migrate only the fixed-lift schema."""
import copy
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics, Plug
from scipy.spatial.transform import Rotation

from export.robot_config import derive_state
from export.robot_scene import apply_initial_state

import os
Plug.Registry().RegisterPlugins(os.environ["ARX_PHYSX_SCHEMA"] + "/plugins/*/resources/")
root = Path(__file__).resolve().parent
load = lambda name: json.loads((root / name).read_text())
scene = load("isaacsim.json")
task = load("task.yaml")
mapping = load("mapping.json")
bodies = [p for p in load("scene_roles.json")["roles"]["robot"] if "/Bodies/" in p]
original_stage = root / "scene.usd"
stage = Usd.Stage.Open(str(original_stage))
stage.SetEditTarget(stage.GetSessionLayer())
joints_root = stage.GetPrimAtPath("/PlacedRobot/Joints")
joints = [str(p.GetPath()) for p in joints_root.GetChildren() if p.IsA(UsdPhysics.Joint)]
lift_path = str(joints_root.GetPath()) + "/joint_lift"
lift = stage.GetPrimAtPath(lift_path)
assert lift.IsA(UsdPhysics.FixedJoint)
anchor = str(joints_root.GetPath()) + "/robot_world_fixed"
lift_m = scene["fixed_joint_positions"]["joint_lift"]
native = scene["initial_joint_positions"]
cache = UsdGeom.XformCache()
before = {p: np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(p))) for p in bodies}
profile_fields = ("articulation_prim", "joint_names", "camera_prims", "camera_calibration", "camera_render_geometry",
                  "finger_prims", "gripper_reference_prim", "physics_dt", "rendering_dt", "commands_per_action",
                  "physics_steps_per_command", "finger_joint_signs", "arm_control", "robot_physics", "reset_pose_frame")
state = {
    "lift_height_m": lift_m,
    "head_pose_rad": [native["joint_h_1"], native["joint_h_2"]],
    "robot_pose": {
        "position_m": scene["initial_robot_pose"]["position"],
        "quaternion_wxyz": scene["initial_robot_pose"]["quaternion_wxyz"],
    },
    "arms": {},
    "grippers": {},
}
for side, offset in [("left", 0), ("right", 7)]:
    state["arms"][side] = [native[n] for n in mapping["joint_names"][offset:offset + 6]]
    lo, hi = mapping["finger_position_ranges"][offset // 7]
    first_finger = mapping["joint_names"][offset + 6][0]
    sign = scene["finger_joint_signs"][offset // 7][0]
    state["grippers"][side] = (native[first_finger] * sign - lo) / (hi - lo)
profile = {
    "schema_version": "arx.robot_profile.v1",
    "profile_id": "charge-earphone-batch-episode003",
    "default_initial_state": state,
    "robot_config": {key: scene[key] for key in profile_fields},
    "mapping": mapping,
    "passive_joint_names": ["joint_wheel1", "joint_wheel2", "joint_wheel3"],
    "control": task["control"],
    "robot_bodies": bodies,
    "robot_joints": joints,
    "world_anchor": anchor,
}
derived, commands = derive_state(profile, state)
assert set(derived) == set(native) | {"joint_lift"}
assert all(abs(derived[k] - v) < 1e-10 for k, v in native.items())
original = UsdPhysics.Joint(lift)
q = original.GetLocalRot0Attr().Get()
axis_parent = Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).apply([0, 0, 1])
position = np.asarray(original.GetLocalPos0Attr().Get())
# Offset the base-side joint frame so that the target DOF has precisely the original fixed transform.
converted = UsdPhysics.PrismaticJoint.Define(stage, lift.GetPath())
converted.CreateAxisAttr("Z")
converted.GetLocalPos0Attr().Set(Gf.Vec3f(*(position - lift_m * axis_parent)))
converted.CreateLowerLimitAttr(lift_m)
converted.CreateUpperLimitAttr(lift_m)
drive = UsdPhysics.DriveAPI.Apply(converted.GetPrim(), "linear")
drive.CreateTypeAttr("force")
drive.CreateStiffnessAttr(0)
drive.CreateDampingAttr(0)
drive.CreateMaxForceAttr(scene["robot_physics"]["lift_drive"]["max_effort_N"])
stage.Flatten().Export(str(root / "rax_compatible_scene.usd"))

apply_initial_state(stage, profile, state)
cache.Clear()
after = {p: np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(p))) for p in bodies}
errors = {p: {"translation_m": float(np.linalg.norm(before[p][3, :3] - after[p][3, :3])),
              "max_matrix_element": float(np.abs(before[p] - after[p]).max())} for p in bodies}
print(json.dumps(errors, indent=2))
assert max(d["translation_m"] for d in errors.values()) < 0.003
assert max(d["max_matrix_element"] for d in errors.values()) < 0.003

def write(name, data):
    (root / name).write_text(json.dumps(data, indent=2) + "\n")

write("ROBOT_DERIVATION.json", {"native_start": native, "source_command": task["start_state"],
      "profile_command": commands, "body_transform_errors": errors, "fixed_lift_m": lift_m})
scene["stage"] = "rax_compatible_scene.usd"
write("isaacsim.json", scene)
write("robot_profile.json", profile)
write("robot_config.json", {"schema_version": "arx.robot_configuration.v1", "profile": "robot_profile.json"})

