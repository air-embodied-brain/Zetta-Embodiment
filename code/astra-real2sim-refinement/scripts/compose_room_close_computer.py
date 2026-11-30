"""Build a static, measured room/task composition using Blender's USD Python."""
import itertools
import json
import math
from pathlib import Path
import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

root = Path(__file__).resolve().parents[1]
task_dir = root / 'runs/close-computer-episode009-foundationpose/tasks/CloseComputerEpisode009FoundationPose/workspace/artifacts'
source = Usd.Stage.Open(str(task_dir / 'scene.usd'))
stage = Usd.Stage.CreateNew(str(root / 'assets/room_close_computer.usda'))
stage.GetRootLayer().subLayerPaths = ['./room_with_robot.usda']

def matrix(prim):
    return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T

def set_local(prim, value):
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    attr = prim.GetAttribute('xformOp:transform:roomTask')
    op = UsdGeom.XformOp(attr) if attr else xf.AddTransformOp(opSuffix='roomTask')
    op.Set(Gf.Matrix4d(value.T.tolist()))
    xf.SetXformOpOrder([op])

def points(prim):
    result = []
    for child in Usd.PrimRange(prim):
        if child.IsA(UsdGeom.Mesh):
            local = np.array(UsdGeom.Mesh(child).GetPointsAttr().Get())
        elif child.IsA(UsdGeom.Cube):
            half = UsdGeom.Cube(child).GetSizeAttr().Get() / 2
            local = np.array(list(itertools.product([-half, half], repeat=3)))
        else:
            continue
        transform = matrix(child)
        result.extend(local @ transform[:3, :3].T + transform[:3, 3])
    return np.array(result)

robot = stage.GetPrimAtPath('/PlacedRobot')
robot_pose = matrix(robot)
source_bodies = source.GetPrimAtPath('/World/Bodies')
lift_before = matrix(stage.GetPrimAtPath('/PlacedRobot/Bodies/lift_1'))
raised_links = []
for body in source_bodies.GetChildren():
    name = body.GetName()
    if name in ['base_link', 'wheel_1', 'wheel_2', 'wheel_3', 'table', 'laptop_base', 'laptop_display']:
        continue
    placed = stage.GetPrimAtPath('/PlacedRobot/Bodies/' + name)
    local = matrix(body)
    local[2, 3] += .4
    set_local(placed, local)
    raised_links.append(name)
joint = stage.GetPrimAtPath('/PlacedRobot/Joints/joint_lift')
for name in ['state:linear:physics:position', 'drive:linear:physics:targetPosition']:
    old = source.GetPrimAtPath('/World/Joints/joint_lift').GetAttribute(name).Get()
    joint.GetAttribute(name).Set(old + .4)
assert joint.GetAttribute('state:linear:physics:position').Get() < joint.GetAttribute('physics:upperLimit').Get()

removed = ['black_tumbler', 'blue_cup', 'charging_cable', 'desk_socket',
           'green_mug', 'phone_stand', 'red_cup', 'tablet_remote', 'tissue_box', 'white_container']
for name in removed:
    prim = stage.GetPrimAtPath('/Room/Room/' + name)
    assert prim, name
    prim.SetActive(False)
table_z = float(points(stage.GetPrimAtPath('/Room/Room/desk/part_000'))[:, 2].max())

# Level the laptop base in world Z while preserving its heading in the robot
# frame. Apply the same rigid correction to the display to retain hinge angle.
base_source = matrix(source.GetPrimAtPath('/World/Bodies/laptop_base'))
display_source = matrix(source.GetPrimAtPath('/World/Bodies/laptop_display'))
source_heading = math.atan2(base_source[1, 0], base_source[0, 0])
robot_rotation = robot_pose[:3, :3]
theta = math.atan2(robot_rotation[1, 0], robot_rotation[0, 0]) + source_heading
def rz(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
for _ in range(3):
    relative = robot_rotation.T @ rz(theta)
    theta += source_heading - math.atan2(relative[1, 0], relative[0, 0])
base_world_rotation = rz(theta)
lid_relative = base_source[:3, :3].T @ display_source[:3, :3]
for name, world_rotation in [('laptop_base', base_world_rotation),
                             ('laptop_display', base_world_rotation @ lid_relative)]:
    prim = stage.GetPrimAtPath('/PlacedRobot/Bodies/' + name)
    prim.SetActive(True)
    UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
    local = matrix(source.GetPrimAtPath('/World/Bodies/' + name))
    local[:3, :3] = robot_rotation.T @ world_rotation
    set_local(prim, local)
bottom = points(stage.GetPrimAtPath('/PlacedRobot/Bodies/laptop_base'))[:, 2].min()
native_z_shift = (table_z - bottom) / robot_rotation[2, 2]
for name in ['laptop_base', 'laptop_display']:
    prim = stage.GetPrimAtPath('/PlacedRobot/Bodies/' + name)
    local = np.linalg.inv(robot_pose) @ matrix(prim)
    local[2, 3] += native_z_shift
    set_local(prim, local)

# Rebuild the three cameras from calibrated optical-to-link extrinsics. Camera
# frames use USD -Z forward / +Y up; input calibration is optical +Z / -Y.
camera_data = json.loads((task_dir / 'cameras.json').read_text())['cameras']
for name, data in camera_data.items():
    parent = '/PlacedRobot/Bodies/' + data['parent_link']
    camera = UsdGeom.Camera.Define(stage, parent + '/room_' + name)
    local = np.array(data['T_parent_from_optical_camera']) @ np.diag([1., -1., -1., 1.])
    set_local(camera.GetPrim(), local)
    k = np.array(data['shared_factory_RGB']['K'])
    width, height = data['resolution']
    focal = 20.
    camera.CreateFocalLengthAttr(focal)
    camera.CreateHorizontalApertureAttr(focal * width / k[0, 0])
    camera.CreateVerticalApertureAttr(focal * height / k[1, 1])
    camera.CreateHorizontalApertureOffsetAttr(focal * (k[0, 2] - width/2) / k[0, 0])
    camera.CreateVerticalApertureOffsetAttr(-focal * (k[1, 2] - height/2) / k[1, 1])
    camera.CreateClippingRangeAttr(Gf.Vec2f(.005, 100.))
    camera.GetPrim().SetCustomDataByKey('renderResolution', Gf.Vec2i(width, height))

# Move the assembly toward the desk only as far as needed for complete base
# support, without changing object positions relative to the robot.
desk_matrix = matrix(stage.GetPrimAtPath('/Room/Room/desk'))
desk_inv = np.linalg.inv(desk_matrix)
desktop_local = points(stage.GetPrimAtPath('/Room/Room/desk/part_000')) @ desk_inv[:3, :3].T + desk_inv[:3, 3]
shell = stage.GetPrimAtPath('/PlacedRobot/Bodies/laptop_base/laptop_base_shell')
shell_local = points(shell) @ desk_inv[:3, :3].T + desk_inv[:3, 3]
excess_y = shell_local[:, 1].max() - desktop_local[:, 1].max()
robot_shift = np.zeros(3)
if excess_y > 0:
    y_axis = desk_matrix[:3, 1]
    robot_shift = -y_axis * (excess_y + .015 / np.linalg.norm(y_axis))
    robot_pose[:3, 3] += robot_shift
    set_local(robot, robot_pose)

report = {'lift_increase_m': .4, 'robot_horizontal_shift_m': robot_shift.tolist(),
          'lift_joint_position_m': joint.GetAttribute('state:linear:physics:position').Get(),
          'removed_tabletop_objects': removed, 'tabletop_z_m': table_z, 'objects': {},
          'preview_physics_frozen': True, 'robot_cameras': list(camera_data),
          'robot_camera_model': 'calibrated ideal pinhole; factory distortion not applied'}
lift_after = matrix(stage.GetPrimAtPath('/PlacedRobot/Bodies/lift_1'))
assert np.allclose(lift_after[:3, 3] - lift_before[:3, 3], robot_rotation @ [0, 0, .4] + robot_shift, atol=1e-8)
for name in ['laptop_base', 'laptop_display']:
    prim = stage.GetPrimAtPath('/PlacedRobot/Bodies/' + name)
    original = matrix(source.GetPrimAtPath('/World/Bodies/' + name))
    world = matrix(prim)
    relative = np.linalg.inv(robot_pose) @ world
    assert np.allclose(relative[:2, 3], original[:2, 3], atol=1e-9)
    report['objects'][name] = {'robot_relative_xy_m': relative[:2, 3].tolist(),
                              'world_position_m': world[:3, 3].tolist(),
                              'lowest_world_z_m': float(points(prim)[:, 2].min())}
base = stage.GetPrimAtPath('/PlacedRobot/Bodies/laptop_base')
actual_base = matrix(base)
assert np.allclose(actual_base[:3, 2], [0, 0, 1], atol=1e-8)
relative_base = np.linalg.inv(robot_pose) @ actual_base
assert abs(math.atan2(relative_base[1, 0], relative_base[0, 0]) - source_heading) < 1e-8
assert abs(points(base)[:, 2].min() - table_z) < 1e-8
# Test all four underside corners, rather than an axis-aligned bounding box.
shell = stage.GetPrimAtPath('/PlacedRobot/Bodies/laptop_base/laptop_base_shell')
shell_points = points(shell)
assert np.sum(np.isclose(shell_points[:, 2], table_z, atol=1e-7)) == 4
desk_inv = np.linalg.inv(matrix(stage.GetPrimAtPath('/Room/Room/desk')))
desktop_local = points(stage.GetPrimAtPath('/Room/Room/desk/part_000')) @ desk_inv[:3, :3].T + desk_inv[:3, 3]
shell_local = shell_points @ desk_inv[:3, :3].T + desk_inv[:3, 3]
assert np.all(shell_local[:, :2] >= desktop_local[:, :2].min(0) - 1e-7)
assert np.all(shell_local[:, :2] <= desktop_local[:, :2].max(0) + 1e-7)
floor_z = points(stage.GetPrimAtPath('/Room/Room/floor'))[:, 2].max()
wheel_gaps = [float(points(stage.GetPrimAtPath(f'/PlacedRobot/Bodies/wheel_{i}'))[:, 2].min() - floor_z) for i in [1, 2, 3]]
assert max(abs(gap) for gap in wheel_gaps) < 1e-7
assert np.allclose(actual_base[:3, :3].T @ matrix(stage.GetPrimAtPath('/PlacedRobot/Bodies/laptop_display'))[:3, :3], lid_relative, atol=1e-8)
report['validation'] = {'wheel_floor_gaps_m': wheel_gaps, 'all_four_laptop_corners_supported': True,
                        'robot_relative_xy_preserved': True, 'laptop_heading_preserved': True,
                        'laptop_hinge_angle_preserved': True, 'base_level_in_world': True}
stage.GetRootLayer().Save()
out = root / 'renders/room_close_computer'
out.mkdir(parents=True, exist_ok=True)
(out / 'placement.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
