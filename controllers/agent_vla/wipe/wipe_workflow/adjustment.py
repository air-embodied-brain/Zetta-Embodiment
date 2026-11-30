"""Build a deterministic pre-Interaction correction from its frozen parameters."""
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def cap(vector, limit):
    length = np.linalg.norm(vector)
    return vector * min(1.0, limit / length) if length else vector


def create(config):
    scene = Path(os.environ["ARX_WIPE_RULE_SCENE"])
    sample = scene.parent / "reset_geometry.json"
    if sample.is_file():
        record = json.loads(sample.read_text())
    else:
        root = Path(__file__).resolve().parent
        files = json.loads((root / "original_geometry.json").read_text())
        record = files[scene.parent.name]
    hull = np.asarray(record["eraser_hull_local_m"])
    with np.load(scene / "initial_ink.npz", allow_pickle=False) as data:
        pixels = np.argwhere(data["alpha"] >= 30)
        rows, columns = pixels.T
        size = data["alpha"].shape[0] - 1
        ink_yz = np.stack(((columns / size - .5) * float(data["width"]),
                           (rows / size) * float(data["height"]) + float(data["z0"])), axis=1)
    trace_path = Path(os.environ["ARX_WIPE_RULE_TRACE"])
    previous = None
    touched = False
    requested = False

    def correction(commit, observation, target):
        nonlocal previous, touched, requested
        geometry = commit.geometry
        wipe = geometry["wipe"]
        board = np.asarray(wipe["board_to_world"])
        base = np.asarray(wipe["right_arm_base_to_world"])
        # Use the actual eraser face normal, expressed in the panel frame.
        eraser = geometry["task_objects"]["eraser"]
        p = np.asarray(eraser["position_m"])
        q = eraser["quaternion_wxyz"]
        r = Rotation.from_quat(q[1:] + q[:1]).as_matrix()
        normal = board[:3, 0]
        outward = r[:, 0] * (1 if np.dot(r[:, 0], normal) >= 0 else -1)
        angle = np.arccos(np.clip(np.dot(outward, normal), -1., 1.))
        points = hull @ r.T + p
        plane = (points - board[:3, 3]) @ board[:3, :3]
        gap = float(plane[:, 0].min())
        timestamp = commit.simulation_time_s
        prior = previous
        previous = timestamp, gap
        touched = touched or wipe["panel_contact_recent"]
        if (requested or touched or prior is None or
                not config["min_gap_m"] <= gap <= config["max_gap_m"] or
                timestamp <= prior[0] or (prior[1] - gap) / (timestamp - prior[0]) < config["closing_speed_m_s"]):
            return None
        axis = np.cross(outward, normal)
        rotvec = np.zeros(3)
        if angle >= np.deg2rad(config["tilt_trigger_deg"]):
            amount = min(np.deg2rad(config["max_turn_deg"]),
                         angle - np.deg2rad(config["tilt_target_deg"]))
            rotvec = axis / np.linalg.norm(axis) * amount
        delta = np.zeros(3)
        if np.linalg.norm(rotvec):
            pivot = np.asarray(geometry["wrist_pose"]["position_m"])
            arm = p - pivot
            delta = arm - Rotation.from_rotvec(rotvec).apply(arm)
        if config.get("ink_offset_trigger_m") is not None:
            near = plane[plane[:, 0] <= gap + .005, 1:].mean(axis=0)
            ink_distances = np.linalg.norm(ink_yz - near, axis=1)
            nearest = ink_yz[int(np.argmin(ink_distances))]
            distance = float(ink_distances.min())
            if distance >= config["ink_offset_trigger_m"]:
                delta += board[:3, 1:] @ cap(nearest - near, config["max_tangent_m"])
        requested = bool(np.linalg.norm(rotvec) or np.linalg.norm(delta))
        with trace_path.open("a") as log:
            log.write(json.dumps({"obs": observation["observation_id"], "time_s": timestamp,
                                  "gap_m": gap, "tilt_deg": float(np.rad2deg(angle)),
                                  "action": "adjust" if requested else "continue"}) + "\n")
        if not requested:
            return None
        return {"role": "interaction", "motion": {
            "delta_xyz_m": (base[:3, :3].T @ cap(delta, .0095)).tolist(),
            "delta_rotvec_rad": (base[:3, :3].T @ rotvec).tolist(),
            "frame": "world", "speed_m_s": .03}}

    return correction
