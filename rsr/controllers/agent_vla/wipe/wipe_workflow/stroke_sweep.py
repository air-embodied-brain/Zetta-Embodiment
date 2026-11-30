"""Stroke routing for board coverage using measured ink and contact.

Geometry uses the authored sponge hull, observed eraser pose, and live measured
ink centroids on the board. Pose changes use only stock relative EEF motions.
"""
import json
import os
from pathlib import Path

import numpy as np

from wipe_workflow.adjustment import cap
from wipe_workflow.panel_clearance import BoardGeometry
from wipe_workflow.strip_route import choose_stroke, footprint_mass


class InkSweep:
    rule_id = "R03"
    role = "interaction"

    def __init__(self, geometry, config):
        self.geometry = geometry
        self.config = config
        self.last = None
        self.no_travel_count = 0
        self.active_motion = None
        self.stroke = None
        self.stroke_started = False

    def next(self, commit, observation, receipt=None):
        wipe = commit.geometry["wipe"]
        state = self.geometry.measured(commit)
        gap = state["gap_m"]
        ink = state["ink_remaining"]
        if ink < .10:
            return {"phase": "complete", "reason": "ink_threshold_reached",
                    "evidence": {"ink_remaining": ink}}
        inventory = wipe["remaining_ink_cells"]
        cells = np.asarray(inventory["centroids_yz_m"], dtype=float)
        pixels = np.asarray(inventory["pixel_counts"])
        if not len(cells):
            return {"phase": "failed", "reason": "ink_measurement_disagreed"}
        hull = state["points_board_m"]
        geometric_contact = hull[hull[:, 0] <= gap + .005, 1:].mean(axis=0)
        physical_contact = wipe.get("last_panel_contact_yz_m")
        site = (np.asarray(physical_contact) if (state["contact"] and physical_contact is not None)
                else geometric_contact)
        observed = {"gap_m": gap, "site_yz_m": site.tolist(), "ink_remaining": ink,
                    "panel_contact": state["contact"]}
        if self.last is not None:
            displacement = np.linalg.norm(np.r_[gap-self.last[0], site-self.last[1]])
            improving = ink < self.last[2] - 1e-9
            self.no_travel_count = self.no_travel_count + 1 if displacement < .0015 and not improving else 0
            if self.no_travel_count > 1:
                return {"phase": "failed", "reason": "repeated_stock_motion_did_not_move_or_erase",
                        "evidence": observed}
        self.last = gap, site, ink
        ready_radius = .006
        if self.stroke is not None:
            current_goal = self.stroke.end_yz if self.stroke_started else self.stroke.start_yz
            near_goal = np.linalg.norm(current_goal - site) <= ready_radius
            remaining = footprint_mass(self.stroke, cells, pixels)
            if remaining == 0 or (self.stroke_started and near_goal):
                self.stroke = None
            elif near_goal:
                self.stroke_started = True
        if self.stroke is None:
            self.stroke = choose_stroke(cells, pixels, site)
            self.stroke_started = np.linalg.norm(self.stroke.start_yz-site) <= ready_radius
        target = self.stroke.end_yz if self.stroke_started else self.stroke.start_yz
        tangent = cap(target-site, .0095)
        cross_gap = .003 if not self.stroke_started and np.linalg.norm(target-site) > .033 else self.config["working_gap_m"]
        normal = np.clip(cross_gap - gap, -.0095, .003)
        if gap > .014:
            tangent = cap(tangent, .005)
        board_delta = cap(np.r_[normal, tangent], .0095)
        delta_world = state["board_rotation"] @ board_delta
        delta = state["arm_rotation"].T @ delta_world
        measured = np.asarray(commit.geometry["task_objects"]["eraser"]["position_m"])
        self.active_motion = measured, delta_world
        return {"phase": "action", "reason": "track_live_ink_and_board_contact",
                "tool": "arx.move_eef", "arguments": {"delta_xyz_m": delta.tolist(),
                                                     "frame": "world", "speed_m_s": .03},
                "evidence": {**observed, "target_yz_m": target.tolist(),
                             "stroke_expected_pixels": self.stroke.expected_pixels,
                             "stroke_started": bool(self.stroke_started)}}


    def on_owned_commit(self, commit, observation):
        """Replan from the measured progress instead of waiting through every pause."""
        if self.active_motion is None or commit.environment_ended:
            return None
        origin, move = self.active_motion
        distance = np.linalg.norm(move)
        if distance < .003:
            return None
        pos = np.asarray(commit.geometry["task_objects"]["eraser"]["position_m"])
        achieved = float(np.dot(pos-origin, move) / distance)
        if achieved >= .86 * distance:
            return self.next(commit, observation, receipt={"measured_projection_m": achieved})
        return None


def factory_from(config):
    geometry = BoardGeometry(Path(os.environ["ARX_WIPE_RULE_SCENE"]))
    trace = Path(os.environ["ARX_WIPE_RULE_TRACE"])
    previous = None
    given = False
    touched = False

    def decide(commit, observation, target):
        nonlocal previous, given, touched
        state = geometry.measured(commit)
        gap = state["gap_m"]
        touched = touched or state["contact"]
        last_gap, previous = previous, gap
        if given or touched or last_gap is None or not config["entry_gap_min_m"] <= gap <= config["entry_gap_max_m"]:
            return None
        step = observation["step_index"]
        given = gap < last_gap
        with trace.open("a") as stream:
            stream.write(json.dumps({"obs": observation["observation_id"], "step": step, "gap_m": gap,
                                     "action": "takeover" if given else "continue"}) + "\n")
        return InkSweep(geometry, config) if given else None

    return decide
