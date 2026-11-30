import json, sys, numpy as np
from pathlib import Path
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation
s=Usd.Stage.Open('scene.usd'); xf=UsdGeom.XformCache()
paper='/DumpTrash/paper_01'; binpath='/DumpTrash/FloorBin'
def world(p): return np.array(xf.GetLocalToWorldTransform(s.GetPrimAtPath(p)))
def points(p): return np.asarray(UsdGeom.Mesh(s.GetPrimAtPath(p)).GetPointsAttr().Get())
def transform(p,m): return (np.c_[p,np.ones(len(p))]@m)[:,:3]
def main(snap, obs):
 obs={**obs.get("metadata", obs), "frame_id":obs["frame_id"]}
 p=snap['rigid'][paper]; pos=np.array(p['position_m']); q=np.array(p['quaternion_wxyz'])
 mesh=paper+'/PaperHull'; hull=transform(points(mesh),world(mesh)@np.linalg.inv(world(paper)))
 moved=hull@Rotation.from_quat(q[[1,2,3,0]]).as_matrix().T+pos
 local=transform(moved,np.linalg.inv(world(binpath)))
 radial=np.linalg.norm(local[:,:2],axis=1)
 # Model the exact tapered wall interior from the 24 measured collision faces.
 # The inner face vertices are the two smaller-radius points at each end.
 margins = []
 for i in range(24):
  path=f'{binpath}/WallCollision_{i:02d}'
  wall=transform(points(path),world(path)@np.linalg.inv(world(binpath)))
  bottom,top=[level[np.argsort(np.linalg.norm(level[:,:2],axis=1))[:2]] for level in (wall[wall[:,2]<.10],wall[wall[:,2]>.10])]
  origin=bottom[0]; normal=np.cross(bottom[1]-origin,top[0]-origin)
  normal*=np.sign(normal[:2]@origin[:2]); normal/=np.linalg.norm(normal)
  margins.extend(-((local-origin)@normal))
 margin=float(min(margins))
 # 17 mm is the top of the floor collider; use the top of wall collision as rim.
 min_z,max_z=local[:,2].min(),local[:,2].max()
 v=np.array(p['velocity']); left=obs['robot_state']['eef']['left']['pose_world']['position_m']
 gap=obs['robot_state']['grippers']['left']['joint_separation_m']
 rim=transform(np.array([[0,0,.319]]),world(binpath))[0,2]
 result=dict(frame_id=obs['frame_id'],steps=snap['steps'],paper_position_m=pos.tolist(), max_radius_m=float(radial.max()), min_inner_wall_margin_m=margin,
  local_min_z_m=float(min_z),local_max_z_m=float(max_z),linear_speed_m_s=float(np.linalg.norm(v[:3])),
  angular_speed_rad_s=float(np.linalg.norm(v[3:])), jaw_separation_m=gap, wrist_z_m=left[2],
  conservative_finger_clearance_over_rim_m=float(left[2]-.25-rim))
 result['inside_and_supported']=bool(margin>=-.002 and .010<=min_z<=.023 and max_z<=.314)
 result['settled']=bool(np.linalg.norm(v[:3])<=.01 and np.linalg.norm(v[3:])<=.2)
 result['released_and_clear']=bool(gap>=.075 and result['conservative_finger_clearance_over_rim_m']>=.08)
 result['physical_pass']=all(result[k] for k in ['inside_and_supported','settled','released_and_clear'])
 return result
if __name__=='__main__':
 print(json.dumps(main(*[json.loads(Path(p).read_text()) for p in sys.argv[1:]]),indent=2))
