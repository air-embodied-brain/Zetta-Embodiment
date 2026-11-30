"""Independent offline geometry check using a saved H20 end scene and a stage."""
import argparse
import json
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

parser = argparse.ArgumentParser()
parser.add_argument("snapshot", type=Path)
args = parser.parse_args()
stage = Usd.Stage.Open(str(Path(__file__).with_name("scene.usd")))
snapshot = json.loads(args.snapshot.read_text())
case_path = "/PlacedRobot/Bodies/earphone"
rack_path = "/PlacedRobot/Bodies/wireless_charger"
cache = UsdGeom.XformCache()

def world(path):
    return np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)))

def mesh(path):
    points = np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath(path)).GetPointsAttr().Get())
    return np.c_[points, np.ones(len(points))]

case = snapshot["rigid"][case_path]
q = case["quaternion_wxyz"]
orientation = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
pose = np.eye(4)
pose[:3, :3] = orientation.T
pose[3, :3] = case["position_m"]
inv_rack = np.linalg.inv(world(rack_path))
hull_path = case_path + "/contact_hull"
case_points = (mesh(hull_path) @ world(hull_path) @ np.linalg.inv(world(case_path)) @ pose @ inv_rack)[:, :3]
base_path = rack_path + "/base_contact"
base_points = (mesh(base_path) @ world(base_path) @ inv_rack)[:, :3]
tray_height = base_points[:, 2].max()
lowest = case_points[:, 2].min()
support_band = case_points[case_points[:, 2] <= lowest + 0.002]
tray_top = base_points[base_points[:, 2] >= tray_height - 0.00005, :2]
tray_polygon = ConvexHull(tray_top)
inside = (support_band[:, :2] @ tray_polygon.equations[:, :2].T
          + tray_polygon.equations[:, 2] <= 0.0005).all(axis=1)
center = pose[3] @ inv_rack
velocity = case["velocity"]
result = {
    "case_center_rack_m": center[:3].tolist(),
    "local_y_up_cos": float(orientation[2, 1]),
    "case_bottom_rack_m": float(lowest),
    "case_top_rack_m": float(case_points[:, 2].max()),
    "tray_surface_rack_m": float(tray_height),
    "case_bottom_to_tray_m": float(lowest - tray_height),
    "support_band_vertices_inside_tray": int(inside.sum()),
    "support_band_vertices_total": int(len(inside)),
    "linear_speed_m_s": float(np.linalg.norm(velocity[:3])),
    "angular_speed_rad_s": float(np.linalg.norm(velocity[3:])),
    "native_evaluator": snapshot["evaluation"],
}
result["geometry_pass"] = bool(
    0.026 <= center[0] <= 0.05 and -0.024 < center[1] < 0.006
    and orientation[2, 1] > 0.88 and case_points[:, 2].max() < 0.078
    and abs(lowest - tray_height) < 0.002 and inside.sum() >= 3
    and np.linalg.norm(velocity[:3]) < 0.010 and np.linalg.norm(velocity[3:]) < 0.10
)
print(json.dumps(result, indent=2))
