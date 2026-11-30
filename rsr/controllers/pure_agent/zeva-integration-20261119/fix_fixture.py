from pathlib import Path
import json, os
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Plug,Gf,Usd,UsdPhysics
Plug.Registry().RegisterPlugins(os.environ['ARX_PHYSX_SCHEMA']+'/plugins/*/resources/')
from export.parameterize import _refresh_checksums
dest=Path('/opt/zetta-rsr/code/rax/artifacts/zeva-integration-20261119/episode')
cfg=json.loads((dest/'isaacsim.json').read_text())
profile=json.loads((dest/'robot_profile.json').read_text())
stage=Usd.Stage.Open(str(dest/cfg['stage']))
path=next(p for p in profile['robot_joints'] if p.endswith('/joint_lift'))
prim=stage.GetPrimAtPath(path)
assert prim.IsA(UsdPhysics.FixedJoint)
original=UsdPhysics.Joint(prim)
axis='Z'
height=profile['default_initial_state']['lift_height_m']
quat=original.GetLocalRot0Attr().Get()
vector=Rotation.from_quat([*quat.GetImaginary(),quat.GetReal()]).apply([0,0,1])
position=np.asarray(original.GetLocalPos0Attr().Get())
joint=UsdPhysics.PrismaticJoint.Define(stage,path)
joint.CreateAxisAttr(axis)
joint.GetLocalPos0Attr().Set(Gf.Vec3f(*(position-height*vector)))
joint.CreateLowerLimitAttr(height)
joint.CreateUpperLimitAttr(height)
drive=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'linear')
drive.CreateStiffnessAttr(100000)
drive.CreateDampingAttr(10000)
drive.CreateMaxForceAttr(100000)
stage.GetRootLayer().Save()
_refresh_checksums(dest)
