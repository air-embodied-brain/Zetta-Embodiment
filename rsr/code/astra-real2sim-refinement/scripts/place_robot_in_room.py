"""Compose the close-computer robot into the room. Run using Blender's Python."""
import json
import math
from pathlib import Path
import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

root = Path(__file__).resolve().parents[1]
task = root / 'runs/close-computer-episode009-foundationpose/tasks/CloseComputerEpisode009FoundationPose/workspace/artifacts/scene.usd'
out = root / 'assets/room_with_robot.usda'
stage = Usd.Stage.CreateNew(str(out))
stage.GetRootLayer().subLayerPaths = ['./room_with_cameras.usd']
robot = UsdGeom.Xform.Define(stage, '/PlacedRobot')
robot.GetPrim().GetReferences().AddReference(str(task), '/World')
for name in ['table', 'laptop_base', 'laptop_display']:
    stage.OverridePrim('/PlacedRobot/Bodies/' + name).SetActive(False)
for name in ['PhysicsScene', 'side_rgb', 'Light', 'Sun']:
    stage.OverridePrim('/PlacedRobot/' + name).SetActive(False)
stage.OverridePrim('/PlacedRobot/Joints/lid_hinge').SetActive(False)
# This is a placement preview, not a simulation. Freeze the copied articulated
# assembly so Kit's reset cannot integrate unsupported bodies or change lift.
for prim in Usd.PrimRange(robot.GetPrim()):
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
    if prim.IsA(UsdPhysics.Joint):
        UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)

# The chair is on the desk's local -Y side. Place the robot on +Y and
# rotate its native -X-facing front toward the desk.
desk = UsdGeom.Xformable(stage.GetPrimAtPath('/Room/Room/desk'))
dm = desk.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
normal = dm.TransformDir(Gf.Vec3d(0, 1, 0)).GetNormalized()
center = dm.ExtractTranslation()
position = np.array([center[0] + normal[0] * .98,
                     center[1] + normal[1] * .98, 0.0])
yaw = math.atan2(normal[1], normal[0])

def mesh_points(parent):
    points = []
    for prim in Usd.PrimRange(parent):
        if prim.IsA(UsdGeom.Mesh):
            matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            points.extend([list(matrix.Transform(Gf.Vec3d(*p))) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()])
    return np.array(points)

wheels = [mesh_points(stage.GetPrimAtPath(f'/PlacedRobot/Bodies/wheel_{i}')) for i in [1, 2, 3]]
floor_points = mesh_points(stage.GetPrimAtPath('/Room/Room/floor'))
floor_z = float(floor_points[:, 2].max())

def rotation(roll, pitch):
    return (Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(yaw)) *
            Gf.Rotation(Gf.Vec3d(0, 1, 0), math.degrees(pitch)) *
            Gf.Rotation(Gf.Vec3d(1, 0, 0), math.degrees(roll)))

def gaps(values):
    rot = Gf.Matrix4d(1).SetRotate(rotation(values[0], values[1]))
    return np.array([min(rot.TransformDir(Gf.Vec3d(*p))[2] for p in pts) + values[2] - floor_z for pts in wheels])

# Solve the three support constraints using the actual wheel mesh vertices.
# A tiny roll/pitch accommodates their slightly different tessellated minima.
values = np.array([0., 0., floor_z - min(p[:, 2].min() for p in wheels)])
for _ in range(8):
    residual = gaps(values)
    if np.max(np.abs(residual)) < 1e-10:
        break
    jac = np.column_stack([(gaps(values + np.eye(3)[j] * 1e-6) - residual) / 1e-6 for j in range(3)])
    values -= np.linalg.solve(jac, residual)
position[2] = values[2]
pose = Gf.Matrix4d(1).SetRotate(rotation(values[0], values[1]))
pose.SetTranslateOnly(Gf.Vec3d(*position))
robot.AddTransformOp(opSuffix='placement').Set(pose)

data = json.loads((root / 'assets/room_camera_data.json').read_text())['cameras']['walkthrough_camera']
camera = UsdGeom.Camera.Define(stage, '/Cameras/placement_review')
camera.CreateFocalLengthAttr(data['frames']['96']['lens'])
camera.CreateHorizontalApertureAttr(data['sensor_width'])
camera.CreateVerticalApertureAttr(data['sensor_width'] * 9/16)
camera.CreateClippingRangeAttr(Gf.Vec2f(.05, 100.))
camera.AddTransformOp().Set(Gf.Matrix4d(data['frames']['96']['matrix']).GetTranspose())

cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render'], useExtentsHint=False)
wheel_min_z = [float(mesh_points(stage.GetPrimAtPath(f'/PlacedRobot/Bodies/wheel_{i}'))[:, 2].min()) for i in [1, 2, 3]]
assert max(abs(z-floor_z) for z in wheel_min_z) < 1e-7
source = Usd.Stage.Open(str(task))
source_lift = UsdGeom.Xformable(source.GetPrimAtPath('/World/Bodies/lift_1')).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
placed_lift = UsdGeom.Xformable(stage.GetPrimAtPath('/PlacedRobot/Bodies/lift_1')).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * pose.GetInverse()
assert Gf.IsClose(source_lift, placed_lift, 1e-7)
stage.GetRootLayer().Save()
report = {'robot_base_position_m': position.tolist(), 'yaw_degrees': math.degrees(yaw),
          'support_roll_pitch_degrees': np.degrees(values[:2]).tolist(),
          'floor_surface_z_m': floor_z, 'wheel_lowest_world_z_m': wheel_min_z,
          'wheel_floor_gaps_m': [z-floor_z for z in wheel_min_z],
          'source_lift_body_translation_m': list(source_lift.ExtractTranslation()),
          'lift_pose_preserved': True, 'camera_source_frame': 96,
          'robot_source': str(task), 'output': str(out)}
(root / 'renders/room_robot').mkdir(parents=True, exist_ok=True)
(root / 'renders/room_robot/placement.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
