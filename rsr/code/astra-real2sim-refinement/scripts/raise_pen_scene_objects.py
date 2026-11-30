"""Raise all bound task bodies by a small diagnostic clearance."""
import json
from pathlib import Path
import sys

import numpy as np
from pxr import Gf, Usd, UsdGeom


root = Path(sys.argv[-1]).resolve()
stage = Usd.Stage.Open(str(root / 'scene.usd'))
cfg_path = root / 'isaacsim.json'
cfg = json.loads(cfg_path.read_text())
cfg['table_prim'] = '/Supports/Table'
cfg['contact_target_id'] = 'pen'
poses = cfg['initial_object_poses']
for name, prim_path in cfg['target_prims'].items():
    if name not in poses:
        continue
    prim = stage.GetPrimAtPath(prim_path)
    xf = UsdGeom.Xformable(prim)
    matrix = np.asarray(xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
    matrix[2, 3] += 0.001
    parent = prim.GetParent()
    parent_matrix = np.asarray(UsdGeom.Xformable(parent).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default())).T
    local = np.linalg.inv(parent_matrix) @ matrix
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(Gf.Matrix4d(local.T.tolist()))
    q = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default()).ExtractRotationQuat()
    poses[name] = {'position_m': matrix[:3, 3].tolist(),
                   'quaternion_wxyz': [q.GetReal(), *q.GetImaginary()]}
stage.GetRootLayer().Save()
cfg_path.write_text(json.dumps(cfg, indent=2) + '\n')
calibration_path = root / 'calibration.json'
calibration = json.loads(calibration_path.read_text())
conversion = calibration['robot']['motion_conversion']
conversion['left_signs'] = [1, 1, 1, 1, 1, 1]
conversion['left_offset_rad'] = [0, 0, 0, 0, 0, 0]
conversion['right_offset_rad'] = [0, 0, 0, 0, 0, 0]
calibration_path.write_text(json.dumps(calibration, indent=2) + '\n')
reset_path = root / 'reset_state.npz'
data = np.load(reset_path, allow_pickle=False)
arrays = {key: data[key] for key in data.files}
data.close()
ids = [str(x) for x in arrays['object_ids']]
arrays['object_positions_m'] = np.asarray([poses[name]['position_m'] for name in ids])
arrays['object_quaternions_wxyz'] = np.asarray([poses[name]['quaternion_wxyz'] for name in ids])
np.savez_compressed(reset_path, **arrays)
