"""Closed-loop wipe coverage using committed tool and board observations.

Geometry uses the authored sponge hull, observed eraser pose, and live measured
ink centroids on the board. Pose changes use only stock relative EEF motions.
"""
import json
import os
from pathlib import Path

import numpy as np

from wipe_workflow.adjustment import cap
from wipe_workflow.panel_clearance import BoardGeometry


def active_patch(cells, pixels, contact_yz, previous_target):
    """Stick to substantial connected patches and leave isolated flecks until later."""
    adjacency = np.linalg.norm(cells[:, None] - cells[None, :], axis=2) < .031
    unseen = set(range(len(cells)))
    groups = []
    while unseen:
        frontier = [min(unseen)]
        unseen.remove(frontier[0])
        group = []
        while frontier:
            i = frontier.pop()
            group.append(i)
            links = sorted(set(np.flatnonzero(adjacency[i])) & unseen)
            unseen.difference_update(links)
            frontier.extend(links)
        groups.append(np.asarray(group, dtype=int))
    masses = np.asarray([pixels[x].sum() for x in groups])
    if previous_target is not None:
        nearby = [i for i, group in enumerate(groups)
                  if np.linalg.norm(cells[group] - previous_target, axis=1).min() < .037
                  and masses[i] >= .30 * masses.max()]
        if nearby:
            return groups[max(nearby, key=lambda i: masses[i])]
    distances = np.asarray([np.linalg.norm(cells[g]-contact_yz, axis=1).min() for g in groups])
    return groups[int(np.argmax(masses / (1.0 + 7.0 * distances)))]


def aim_at_remaining_ink(cells, pixels, contact_yz, repeat):
    """Return a local sweep waypoint that crosses a surviving ink cell."""
    vector = cells - contact_yz
    distance = np.linalg.norm(vector, axis=1)
    score = distance - .003 * np.log1p(pixels)
    nearest = int(np.argmin(score))
    if distance[nearest] >= .006:
        ray = vector[nearest] / distance[nearest]
        return cells[nearest] + .005 * ray
    nearby = (distance < .034) & (distance >= .006)
    if np.any(nearby):
        candidates = np.flatnonzero(nearby)
        i = candidates[int(np.argmin(score[nearby]))]
        return cells[i] + .005 * vector[i] / distance[i]
    # When the active ink falls under the stationary footprint, move across it.
    direction = np.array([0., 1.]) if repeat % 4 < 2 else np.array([1., 0.])
    sign = 1 if repeat % 2 else -1
    return cells[nearest] + sign * .009 * direction


class InkSweep:
    rule_id = "R03"
    role = "interaction"

    def __init__(self, geometry, config):
        self.geometry = geometry
        self.config = config
        self.last = None
        self.near_cell_attempt = 0
        self.no_travel_count = 0
        self.target = None
        self.active_motion = None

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
            self.near_cell_attempt = 0 if improving else self.near_cell_attempt + 1
        self.last = gap, site, ink
        patch = active_patch(cells, pixels, site, self.target)
        target = self.target = aim_at_remaining_ink(cells[patch], pixels[patch], site, self.near_cell_attempt)
        tangent = cap(target-site, .0095)
        normal = np.clip(self.config["working_gap_m"] - gap, -.0095, .003)
        # Establish proximity while moving towards the relevant ink patch.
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
                "evidence": {**observed, "target_yz_m": target.tolist()}}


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
