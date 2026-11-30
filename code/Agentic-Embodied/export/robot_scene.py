"""USD application of an explicit robot state; task prims are never moved."""
import math
import numpy as np
from scipy.spatial.transform import Rotation
from .robot_config import derive_state

def matrix(position,quaternion):
    result=np.eye(4);q=np.array(quaternion,dtype=float)
    result[:3,:3]=Rotation.from_quat(q[[1,2,3,0]]).as_matrix();result[:3,3]=position
    return result

def joint_frame(joint,index):
    q=getattr(joint,f'GetLocalRot{index}Attr')().Get()
    return matrix(list(getattr(joint,f'GetLocalPos{index}Attr')().Get()),[q.GetReal(),*q.GetImaginary()])

def apply_initial_state(stage,profile,state):
    from pxr import Gf,UsdGeom,UsdPhysics,PhysxSchema
    # Older room exports baked the lift displacement into a fixed joint.
    # Restore the declared laptop-profile DOF and its unshifted joint frame
    # before forward kinematics; edits remain in the caller's edit layer.
    lift_path='/PlacedRobot/Joints/joint_lift'
    lift=stage.GetPrimAtPath(lift_path)
    if profile['profile_id']=='laptop-v1' and lift.IsA(UsdPhysics.FixedJoint):
        from pxr import Usd,Sdf
        from .robot_config import PROFILE_DIR
        reference=Usd.Stage.Open(str(PROFILE_DIR/'robot.usda'))
        original=UsdPhysics.PrismaticJoint(reference.GetPrimAtPath(lift_path))
        if not original:
            raise ValueError('Canonical laptop lift must be prismatic')
        for relationship in ('physics:body0','physics:body1'):
            if lift.GetRelationship(relationship).GetTargets()!=original.GetPrim().GetRelationship(relationship).GetTargets():
                raise ValueError('Legacy lift body bindings differ from canonical profile')
        Sdf.CreatePrimInLayer(stage.GetEditTarget().GetLayer(),Sdf.Path(lift_path).GetParentPath())
        Sdf.CopySpec(reference.GetRootLayer(),lift_path,stage.GetEditTarget().GetLayer(),lift_path)
    positions,_=derive_state(profile,state)
    cfg=profile['robot_config'];base=cfg['articulation_prim']
    world_pose=matrix(state['robot_pose']['position_m'],state['robot_pose']['quaternion_wxyz'])
    anchor=UsdPhysics.Joint(stage.GetPrimAtPath(profile['world_anchor']))
    if not anchor or anchor.GetBody0Rel().GetTargets() or [str(x) for x in anchor.GetBody1Rel().GetTargets()]!=[base]:raise ValueError('Expected explicit world-to-base anchor')
    frame=world_pose @ joint_frame(anchor,1)
    q=Rotation.from_matrix(frame[:3,:3]).as_quat()
    anchor.GetLocalPos0Attr().Set(Gf.Vec3f(*frame[:3,3]));anchor.GetLocalRot0Attr().Set(Gf.Quatf(float(q[3]),Gf.Vec3f(*q[:3])))
    world={base:world_pose};pending=[]
    for path in profile['robot_joints']:
        if path==profile['world_anchor']:continue
        prim=stage.GetPrimAtPath(path)
        if not prim or not prim.IsA(UsdPhysics.Joint):raise ValueError('Missing robot joint '+path)
        pending.append(UsdPhysics.Joint(prim))
    while pending:
        remaining=[]
        for joint in pending:
            body0=[str(x) for x in joint.GetBody0Rel().GetTargets()];body1=[str(x) for x in joint.GetBody1Rel().GetTargets()]
            if len(body0)!=1 or len(body1)!=1:raise ValueError('Robot joints must have two bodies')
            if body0[0] not in world:remaining.append(joint);continue
            motion=np.eye(4);prim=joint.GetPrim();name=prim.GetName()
            if prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.PrismaticJoint):
                value=positions[name]
                angular=prim.IsA(UsdPhysics.RevoluteJoint)
                axis_name=prim.GetAttribute('physics:axis').Get();axis=np.eye(3)['XYZ'.index(axis_name)]
                if angular:motion[:3,:3]=Rotation.from_rotvec(axis*value).as_matrix()
                else:motion[:3,3]=axis*value
                # Physical joint-limit locks, not a compliant position hold.
                # Keep the DOF for measured state and explicit future retargeting.
                if name in ('joint_lift','joint_h_1','joint_h_2'):
                    locked_value=math.degrees(value) if angular else value
                    prim.GetAttribute('physics:lowerLimit').Set(locked_value)
                    prim.GetAttribute('physics:upperLimit').Set(locked_value)
                channel='angular' if angular else 'linear'
                drive=UsdPhysics.DriveAPI(prim,channel)
                drive.GetTargetPositionAttr().Set(math.degrees(value) if angular else value)
                drive.CreateTargetVelocityAttr(0.0)
                state_api=PhysxSchema.JointStateAPI.Apply(prim,channel)
                state_api.CreatePositionAttr(math.degrees(value) if angular else value);state_api.CreateVelocityAttr(0.0)
            world[body1[0]]=world[body0[0]] @ joint_frame(joint,0) @ motion @ np.linalg.inv(joint_frame(joint,1))
        if len(remaining)==len(pending):raise ValueError('Disconnected/cyclic robot joint graph')
        pending=remaining
    if set(world)!=set(profile['robot_bodies']):raise ValueError('Robot body ownership differs from profile')
    cache=UsdGeom.XformCache()
    for path,value in world.items():
        prim=stage.GetPrimAtPath(path);xf=UsdGeom.Xformable(prim)
        parent=np.array(cache.GetParentToWorldTransform(prim)).T
        local=value if xf.GetResetXformStack() else np.linalg.inv(parent)@value
        # Canonical bodies are siblings; preserve cameras/visuals beneath each body.
        reset=xf.GetResetXformStack();op=xf.MakeMatrixXform();op.Set(Gf.Matrix4d(local.T.tolist()));xf.SetResetXformStack(reset)
        rb=UsdPhysics.RigidBodyAPI(prim);rb.CreateVelocityAttr(Gf.Vec3f(0));rb.CreateAngularVelocityAttr(Gf.Vec3f(0))
    return {'profile_id':profile['profile_id'],'body_count':len(world),'joint_count':len(profile['robot_joints'])}
