"""Strict, simulator-local Isaac Sim scene manifest."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any

CAMERAS = ("front_rgb", "left_rgb", "right_rgb")

def load_isaac_scene(path: str | Path) -> dict[str, Any]:
    manifest_path = Path(path).resolve(strict=True)
    value = json.loads(manifest_path.read_text())
    if value.get("schema_version") != "arx.isaacsim.scene.v1":
        raise ValueError("unsupported Isaac scene schema")
    if "arm_control" in value:
        from robots.arx.arm_control import validate_arm_control
        value["arm_control"] = validate_arm_control(value["arm_control"])
    if not isinstance(value.get("stage"), str) or not value["stage"]:
        raise ValueError("Isaac scene requires stage")
    if "robot_physics" in value:
        from robots.arx.physics_contract import calibration_robot_physics
        calibration_robot_physics({"robot": {"isaacsim_physics": value["robot_physics"]}})
    cameras = value.get("camera_prims")
    if not isinstance(cameras, dict) or tuple(cameras) != CAMERAS or not all(isinstance(v, str) and v for v in cameras.values()):
        raise ValueError(f"camera_prims must contain {CAMERAS} in order")
    joints = value.get("joint_names")
    if not isinstance(joints, list) or len(joints) != 14 or not all((isinstance(v, str) and v) or (isinstance(v, list) and all(isinstance(n, str) and n for n in v)) for v in joints):
        raise ValueError("joint_names must contain 14 names")
    for key in ("articulation_prim", "target_prim"):
        if not isinstance(value.get(key), str) or not value[key].startswith("/"):
            raise ValueError(f"{key} must be an absolute USD prim path")
    auxiliary_hold = value.get("auxiliary_joint_hold")
    if auxiliary_hold is not None:
        if not isinstance(auxiliary_hold, dict) or not isinstance(auxiliary_hold.get("joint_lift"), dict):
            raise ValueError("auxiliary_joint_hold must declare joint_lift")
        hold = auxiliary_hold["joint_lift"]
        if (hold.get("mode") != "position_drive_plus_constant_effort"
                or not isinstance(hold.get("position_m"), (int, float))
                or not isinstance(hold.get("effort_N"), (int, float))):
            raise ValueError("unsupported joint_lift auxiliary hold declaration")
        import math
        if not math.isfinite(float(hold["position_m"])) or not math.isfinite(float(hold["effort_N"])):
            raise ValueError("joint_lift hold values must be finite")
    fingers = value.get("finger_prims")
    if not isinstance(fingers, list) or len(fingers) != 2 or not all(isinstance(v, str) and v.startswith("/") for v in fingers):
        raise ValueError("finger_prims must contain two absolute USD prim paths")
    task_objects = value.get("task_object_prims")
    if not isinstance(task_objects, dict) or not task_objects or not all(
        isinstance(key, str) and key and isinstance(path, str) and path.startswith("/")
        for key, path in task_objects.items()
    ):
        raise ValueError("task_object_prims must map explicit task object IDs to absolute prim paths")
    if value["target_prim"] not in task_objects.values():
        raise ValueError("target_prim must have an explicit task object ID")
    wrist = value.get("gripper_reference_prim")
    if not isinstance(wrist, str) or not wrist.startswith("/"):
        raise ValueError("gripper_reference_prim must be an absolute wrist prim path")
    sensors = value.get("finger_contact_sensors", [])
    if not isinstance(sensors, list) or len(sensors) not in (0, 2) or not all(isinstance(v, str) and v.startswith("/") for v in sensors):
        raise ValueError("finger_contact_sensors must be empty or contain two absolute USD prim paths")
    stage = (manifest_path.parent / value["stage"]).resolve()
    if not stage.is_file():
        raise ValueError(f"Isaac USD stage does not exist: {stage}")
    fluids = value.get("particle_fluids", [])
    if not isinstance(fluids, list):
        raise ValueError("particle_fluids must be a list")
    if fluids:
        from robots.arx.particle_fluids import load_particle_resets
        load_particle_resets(manifest_path.parent, fluids)
    value["target_object_id"] = next(key for key, prim in task_objects.items()
                                     if prim == value["target_prim"])
    value["manifest_path"] = str(manifest_path)
    value["stage"] = str(stage)
    return value
