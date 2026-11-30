"""Read-only yaw measurement from archived simulator snapshots; never called by controller."""
import argparse
import json
import math
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom

RACK = "/PlacedRobot/Bodies/wireless_charger"
CASE = "/PlacedRobot/Bodies/earphone"

def wrap_axis(angle):
    return (angle + 90) % 180 - 90

def angle_of(vector):
    return math.degrees(math.atan2(vector[1], vector[0]))

def measure(episode, snapshot, log=None):
    spec = json.loads((episode / "isaacsim.json").read_text())
    stage = Usd.Stage.Open(str(episode / spec["stage"]))
    rack = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(RACK)))[:3,:3].T
    case = json.loads(snapshot.read_text())["rigid"][CASE]
    q = case["quaternion_wxyz"]
    relative = rack.T @ Rotation.from_quat([*q[1:], q[0]]).as_matrix()
    result = {"width_yaw_deg": wrap_axis(angle_of(relative[:, 0])),
              "face_normal_yaw_deg": wrap_axis(angle_of(relative[:, 2]) + 90),
              "nominal_up_tilt_deg": math.degrees(math.acos(np.clip(relative[2, 1], -1, 1))),
              "intended_face_toward_robot": bool(relative[1, 2] < 0),
              "width_elevation_deg": math.degrees(math.asin(np.clip(relative[2, 0], -1, 1)))}
    if log is not None:
        matches = re.findall(r"^held face (\S+) (\[.*?\]) (\[.*?\])", log.read_text(), re.M)
        if matches:
            frame, _, normal = matches[-1]
            result["held_face_frame"] = frame
            result["held_face_yaw_deg"] = wrap_axis(angle_of(rack.T @ np.array(json.loads(normal))) + 90)
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", type=Path)
    parser.add_argument("--episode", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    if args.collection:
        rows = []
        for result in sorted(args.collection.glob("*/result.json")):
            item = json.loads(result.read_text())
            if item.get("success") is not True:
                continue
            root = Path(item["root"])
            analysis = measure(Path(item["episode"]), root / "last-end-scene.json",
                               root / "agent-workspace/output/collection-controller.log")
            rows.append({"attempt":result.parent.name,"episode":item["source"],
                         "reset_delta_m":item["delta_m"],**analysis})
        print(json.dumps(rows, indent=2))
    else:
        print(json.dumps(measure(args.episode, args.snapshot, args.log), indent=2))

