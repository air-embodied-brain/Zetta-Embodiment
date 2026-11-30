"""Add a near-board stall entry cue to the conventional takeover trigger."""
import json
import os
from pathlib import Path

import numpy as np

from wipe_workflow.align_then_sweep import LevelAtEntry
from wipe_workflow.panel_clearance import BoardGeometry


def factory_from(module, config):
    direct = module.factory_from(config)

    class LeveledSweep(LevelAtEntry, module.InkSweep):
        pass
    geometry = BoardGeometry(Path(os.environ["ARX_WIPE_RULE_SCENE"]))
    log = Path(os.environ["ARX_WIPE_RULE_TRACE"])
    contact_seen = False
    handed_off = False
    waiting_since = None

    def decide(commit, observation, target):
        nonlocal contact_seen, handed_off, waiting_since
        state = geometry.measured(commit)
        contact_seen = contact_seen or state["contact"]
        if contact_seen or handed_off:
            return None
        action = direct(commit, observation, target)
        if action is not None:
            handed_off = True
            return LeveledSweep(action.geometry, config)

        gap = state["gap_m"]
        if not config["entry_gap_max_m"] < gap <= config["outer_gap_m"]:
            waiting_since = None
            return None
        points = state["points_board_m"]
        site = points[points[:, 0] <= gap + .005, 1:].mean(axis=0)
        cells = np.asarray(commit.geometry["wipe"]["remaining_ink_cells"]["centroids_yz_m"])
        if len(cells) == 0:
            waiting_since = None
            return None
        nearest = float(np.min(np.linalg.norm(cells - site, axis=1)))
        if nearest > config["outer_ink_distance_m"]:
            waiting_since = None
            return None
        now = commit.simulation_time_s
        waiting_since = now if waiting_since is None else waiting_since
        if now - waiting_since < config["outer_dwell_s"]:
            return None
        handed_off = True
        with log.open("a") as stream:
            stream.write(json.dumps({"obs": observation["observation_id"], "gap_m": gap,
                                     "outer_dwell_s": now - waiting_since,
                                     "nearest_remaining_ink_m": nearest, "action": "takeover",
                                     "cue": "unresolved_near_board_approach"}) + "\n")
        return LeveledSweep(geometry, config)

    return decide
