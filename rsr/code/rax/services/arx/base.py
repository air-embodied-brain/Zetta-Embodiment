"""Bounded planar base motion through the existing world-anchor constraint.

This is an idealized planar platform, not a wheel traction/dynamics controller.
Only the robot anchor moves; task objects remain physics-owned in world space.
"""
import math
import numpy as np

def move(session,delta_xy_m,yaw_rad=0.0,frame='base',speed_m_s=.05):
    from pxr import Gf,UsdPhysics
    from scipy.spatial.transform import Rotation
    from export.robot_scene import matrix,joint_frame
    if session.robot_profile is None:raise ValueError('Base motion requires a robot profile')
    delta=np.asarray(delta_xy_m,dtype=float)
    if delta.shape!=(2,) or not np.isfinite(delta).all() or not math.isfinite(yaw_rad):raise ValueError('Finite planar motion required')
    if np.linalg.norm(delta)>.25 or abs(yaw_rad)>.35:raise ValueError('Base move bounded to .25m and .35rad per call')
    if not 0<speed_m_s<=.1:raise ValueError('Base speed must be in (0,.1]m/s')
    if frame not in ('base','world'):raise ValueError('frame must be base or world')
    position,quaternion=session.robot.get_world_pose();start=matrix(position,quaternion)
    world_delta=np.r_[delta,0.]
    if frame=='base':world_delta=start[:3,:3]@np.diag([-1.,-1.,1.])@world_delta
    world_delta[2]=0
    anchor=UsdPhysics.Joint(session.stage.GetPrimAtPath(session.robot_profile['world_anchor']))
    dt=float(session.config['physics_dt'])*int(session.config.get('physics_steps_per_command',10))*int(session.config.get('commands_per_action',4))
    duration=max(float(np.linalg.norm(delta))/speed_m_s,abs(yaw_rad)/.2,dt)
    count=max(1,math.ceil(duration/dt));hold=session._last_command.copy()
    for i in range(count):
        alpha=(i+1)/count;pose=start.copy()
        pose[:3,3]+=alpha*world_delta
        pose[:3,:3]=Rotation.from_rotvec([0,0,alpha*yaw_rad]).as_matrix()@start[:3,:3]
        target=pose@joint_frame(anchor,1);q=Rotation.from_matrix(target[:3,:3]).as_quat()
        anchor.GetLocalPos0Attr().Set(Gf.Vec3f(*target[:3,3]));anchor.GetLocalRot0Attr().Set(Gf.Quatf(float(q[3]),Gf.Vec3f(*q[:3])))
        session.step(hold,observe=False)
    return {'actions':count,'requested_delta_xy_m':delta.tolist(),'requested_yaw_rad':yaw_rad,
            'frame':frame,'actuation_model':'bounded_planar_anchor','task_objects_repositioned':False}
