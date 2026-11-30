"""Prequalify complete left stock return routes against the existing collider sweep."""
import math
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from robots.arx.gateway.contracts import EefArgs

def pose_rotation(pose):
    w,x,y,z=pose["quaternion_wxyz"]
    return Rotation.from_quat([x,y,z,w]).as_matrix()

def candidate_routes(env, current, target, *, elevated_first=False):
    from pxr import UsdGeom
    start=np.array(current.left_wrist["position_m"])
    start_r=pose_rotation(current.left_wrist)
    goal=np.array(target["position_m"])
    goal_r=pose_rotation(target)
    direct=[(goal,goal_r)]
    cup=current.cup
    up=pose_rotation(cup)[2,2]
    params=env.task.success["parameters"]
    rim=(cup["position_m"][2]+params["cup_inside_rim_z_m"]*up
         +params["cup_inside_rim_radius_m"]*math.sqrt(max(0,1-up*up)))
    cache=UsdGeom.BBoxCache(0.,[UsdGeom.Tokens.default_,UsdGeom.Tokens.proxy,
                              UsdGeom.Tokens.guide,UsdGeom.Tokens.render])
    wrist=current.left_wrist
    paths=list(env.physics_diagnostics()["left_finger_poses"])
    paths.append(env.config["camera_prims"]["left_rgb"].rsplit("/",1)[0])
    lowest=min(cache.ComputeWorldBound(env._stage.GetPrimAtPath(path)).ComputeAlignedRange().GetMin()[2]
               for path in paths)
    height=max(start[2],goal[2],rim+(wrist["position_m"][2]-lowest)+.002)
    raised=[(np.r_[start[:2],height],start_r),(np.r_[goal[:2],height],start_r),(goal,goal_r)]
    yield from (("elevated",raised),("direct",direct)) if elevated_first else (("direct",direct),("elevated",raised))

def stock_route(command, eef_planner, current, waypoints, world_to_command, opening=None):
    """Use the same stock solver for both the combined preview and each write."""
    cursor=(opening.targets[-1] if opening is not None else command).copy()
    p=np.array(current.left_wrist["position_m"])
    r=pose_rotation(current.left_wrist)
    targets=[opening.targets] if opening is not None else []
    moves=[]
    for point,rotation in waypoints:
        translation=point-p
        rot=Rotation.from_matrix(rotation@r.T).as_rotvec()
        distance=np.linalg.norm(translation)
        angle=np.linalg.norm(rot)
        if distance<=.00015 and angle<=.003:
            continue
        count=max(1,math.ceil(distance/.010),math.ceil(angle/.1))
        step=world_to_command@(translation/count)
        angular_step=world_to_command@(rot/count)
        args=EefArgs(frame="world",speed_m_s=.03,delta_xyz_m=step.tolist(),
                     delta_rotvec_rad=angular_step.tolist())
        for _ in range(count):
            planned=eef_planner.prepare(args,SimpleNamespace(command=cursor))
            targets.append(planned.targets)
            cursor=planned.targets[-1].copy()
            moves.append({"arm":"left",**args.model_dump()})
        p,r=point,rotation
    return moves,SimpleNamespace(targets=np.concatenate(targets) if targets else command[None])
