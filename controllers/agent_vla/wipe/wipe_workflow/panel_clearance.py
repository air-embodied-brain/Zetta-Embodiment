"""Measure and refine the eraser's normal clearance before it touches the board."""
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from wipe_workflow.adjustment import cap


class BoardGeometry:
    def __init__(self, scene):
        sample = scene.parent / "reset_geometry.json"
        if sample.is_file():
            source = json.loads(sample.read_text())
        else:
            archive = Path(__file__).with_name("original_geometry.json")
            layouts = json.loads(archive.read_text())
            source = layouts[scene.name if scene.name in layouts else scene.parent.name]
        self.hull = np.asarray(source["eraser_hull_local_m"])

    def measured(self, commit):
        wipe = commit.geometry["wipe"]
        board = np.asarray(wipe["board_to_world"])
        arm = np.asarray(wipe["right_arm_base_to_world"])
        p = commit.geometry["task_objects"]["eraser"]
        q = p["quaternion_wxyz"]
        position = np.asarray(p["position_m"])
        rotation = Rotation.from_quat(q[1:] + q[:1])
        points = (rotation.apply(self.hull) + position - board[:3, 3]) @ board[:3, :3]
        return {
            "gap_m": float(points[:, 0].min()),
            "board_rotation": board[:3, :3],
            "arm_rotation": arm[:3, :3],
            "points_board_m": points,
            "contact": wipe["panel_contact_recent"],
            "ink_remaining": wipe["ink_remaining_fraction"],
        }


class ClearanceAdjustment:
    rule_id = "R02"
    role = "interaction"

    def __init__(self, geometry, config):
        self.geometry = geometry
        self.config = config
        self.previous_gap = None

    def next(self, commit, observation, receipt=None):
        state = self.geometry.measured(commit)
        gap = state["gap_m"]
        evidence = {"gap_m": gap, "ink_remaining": state["ink_remaining"], "contact": state["contact"]}
        if state["contact"]:
            return {"phase": "failed", "reason": "board_contact_already_started",
                    "evidence": evidence}
        if gap <= self.config["target_gap_m"] + .0015:
            return {"phase": "complete", "reason": "pre_contact_clearance_reached", "evidence": evidence}
        if self.previous_gap is not None and gap >= self.previous_gap - .001:
            return {"phase": "failed", "reason": "requested_clearance_change_did_not_arrive",
                    "evidence": evidence}
        self.previous_gap = gap
        move = -state["board_rotation"][:, 0] * min(gap - self.config["target_gap_m"], .0095)
        return {"phase": "action", "reason": "correct_clearance_before_wiping",
                "tool": "arx.move_eef", "arguments": {
                    "delta_xyz_m": (state["arm_rotation"].T @ cap(move, .0095)).tolist(),
                    "frame": "world", "speed_m_s": .03},
                "evidence": evidence}


def factory_from(config):
    geometry = BoardGeometry(Path(os.environ["ARX_WIPE_RULE_SCENE"]))
    events = Path(os.environ["ARX_WIPE_RULE_TRACE"])
    prior = None
    touched = False
    fired = False

    def decide(commit, observation, target):
        nonlocal prior, touched, fired
        state = geometry.measured(commit)
        gap = state["gap_m"]
        sample = commit.simulation_time_s, gap
        previous, prior = prior, sample
        touched = touched or state["contact"]
        if touched or fired or previous is None or sample[0] <= previous[0]:
            return None
        normal_speed = (previous[1] - gap) / (sample[0] - previous[0])
        if not config["min_gap_m"] <= gap <= config["max_gap_m"]:
            return None
        fired = bool(normal_speed >= config["normal_speed_m_s"] and gap > config["risk_gap_m"])
        with events.open("a") as log:
            log.write(json.dumps({"obs": observation["observation_id"], "time_s": sample[0],
                                  "gap_m": gap, "normal_speed_m_s": normal_speed,
                                  "action": "adjust" if fired else "continue"}) + "\n")
        return ClearanceAdjustment(geometry, config) if fired else None

    return decide
