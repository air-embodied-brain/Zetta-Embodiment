"""ChargePhone pre-stage risk detection and bounded corrective motions."""
from pathlib import Path
import json

import numpy as np

from phone_workflow.evidence import PAD_X, measure, rotation


def build(settings):
    history = []
    used = set()
    initial_z = None
    lifted = False

    def evaluate(commit, observation, target):
        nonlocal initial_z, lifted
        g = commit.geometry
        row = measure({"rollout_geometry": {**observation, "geometry": g},
                       "step_intent": {"target": list(map(float, target))}})
        if initial_z is None:
            initial_z = row["phone"][2]
        previous = history[-1] if history else row
        history.append(row)
        history[:] = history[-6:]
        if row["phone"][2] - initial_z > .045 and row["distance"] < .13:
            lifted = True
        if len(history) < 4:
            return
        arm = rotation(g["right_arm_base"])
        offset = row["hand_local"]
        speed = settings["speed_m_s"]
        role = None
        delta_world = None
        if not lifted and "contact" not in used and settings["contact_enabled"]:
            incoming = offset[2] - history[-4]["hand_local"][2]
            short, long = offset[:2]
            short_limit = settings["contact_short_limit_m"]
            long_limit = settings["contact_limit_m"]
            if (.084 < offset[2] < .108 and abs(short) < .052 and incoming < -.001
                    and row["jaw"] < -3.1 and not any(row["contacts"])
                    and (abs(short) > short_limit or abs(long) > long_limit)):
                xy = np.array([short if abs(short) > short_limit else 0.,
                               long if abs(long) > long_limit else 0., 0.])
                delta_world = rotation(g["task_objects"]["phone"]).apply(-xy)
                role = "contact"
        if lifted and "release" not in used and settings["release_enabled"]:
            x, y, z = row["bottom"]
            stand = g["task_objects"]["wireless_charger"]
            # Check after the phone is oriented over the charger on the final approach.
            # At the leading edge of jaw opening there is still a held phone to move.
            opening_starts = row["jaw"] < -2.88 and row["jaw"] < previous["jaw"] - .006
            descending = z - history[-4]["bottom"][2] < -.003
            poised = .013 < z < .058 and abs(z - history[-4]["bottom"][2]) < .009
            front, rear = settings["release_y_m"]
            side_risk = abs(x - PAD_X) > settings["release_x_m"]
            if (row["axis_z"] > .75 and row["distance"] < .13 and row["jaw"] > -3.06
                    and .008 < z < .135 and abs(y) < .08 and abs(x - PAD_X) < .08
                    and (poised or opening_starts or (.039 < z < .058 and descending))
                    and (side_risk or y < front or y > rear)):
                delta_local = np.array([PAD_X-x if side_risk else 0.,
                                        -.012-y if y < front or y > rear else 0., 0.])
                delta_world = rotation(stand).apply(delta_local)
                role = "release"
        if role is None:
            return None
        used.add(role)
        norm = np.linalg.norm(delta_world)
        if norm > .0099:
            delta_world *= .0099 / norm
        return {"role": role, "motion": {
            "delta_xyz_m": arm.inv().apply(delta_world).tolist(), "frame": "world", "speed_m_s": speed}}

    return evaluate


def from_snapshot(path):
    snapshot = json.loads(Path(path).read_text())
    return build(snapshot["parameters"])
