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
        rotation_world = np.zeros(3)
        if not lifted and "contact" not in used and settings["contact_enabled"]:
            incoming = offset[2] - history[-4]["hand_local"][2]
            short = offset[0]
            threshold = settings["contact_short_limit_m"]
            same_side = all(np.sign(p["hand_local"][0]) == np.sign(short)
                            and abs(p["hand_local"][0]) > threshold for p in history[-3:])
            if (same_side and .084 < offset[2] < .100 and abs(short) < .052
                    and incoming < -.001 and row["jaw"] < -3.1 and not any(row["contacts"])):
                delta_world = rotation(g["task_objects"]["phone"]).apply([-short, 0., 0.])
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
            stable_hold = (any(row["contacts"])
                           and np.linalg.norm(row["hand_local"] - history[-4]["hand_local"]) < .010)
            check_early = .039 < z < .060 and descending
            tilt_risk = row["axis_z"] < np.cos(np.deg2rad(settings["tilt_limit_deg"]))
            offset_risk = side_risk or y < front or y > rear
            if (row["axis_z"] > .58 and row["distance"] < .13 and row["jaw"] > -3.04
                    and .010 < z < .125 and abs(y) < .105 and abs(x - PAD_X) < .085
                    and stable_hold and (poised or opening_starts or check_early) and offset_risk):
                delta_local = np.array([PAD_X-x if side_risk else 0.,
                                        -.012-y if y < front or y > rear else 0., 0.])
                delta_world = rotation(stand).apply(delta_local)
                if tilt_risk:
                    phone = g["task_objects"]["phone"]
                    phone_axis = rotation(phone).apply([0., 1., 0.])
                    if phone_axis[2] < 0:
                        phone_axis = -phone_axis
                    upright = rotation(stand).apply([0., 0., 1.])
                    turn_axis = np.cross(phone_axis, upright)
                    turn_norm = np.linalg.norm(turn_axis)
                    if turn_norm > 1e-6:
                        from scipy.spatial.transform import Rotation
                        rotation_world = .099 * turn_axis / turn_norm
                        edge_world = rotation(stand).apply(row["bottom"]) + np.asarray(stand["position_m"])
                        radius = edge_world - np.asarray(g["wrist_pose"]["position_m"])
                        rise = (Rotation.from_rotvec(rotation_world).apply(radius) - radius)[2]
                        delta_world[2] -= max(0., rise)
                role = "release"
        if role is None:
            return None
        used.add(role)
        norm = np.linalg.norm(delta_world)
        if norm > .0099:
            delta_world *= .0099 / norm
        return {"role": role, "motion": {
            "delta_xyz_m": arm.inv().apply(delta_world).tolist(),
            "delta_rotvec_rad": arm.inv().apply(rotation_world).tolist(),
            "frame": "world", "speed_m_s": speed}}

    return evaluate


def from_snapshot(path):
    snapshot = json.loads(Path(path).read_text())
    return build(snapshot["parameters"])
