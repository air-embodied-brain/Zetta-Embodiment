from pathlib import Path
import sys,os,json,numpy as np
from scipy.spatial.transform import Rotation
P=Path(__file__).parent;sys.path.insert(0,'/opt/zetta-rsr/code/Agentic-Embodied');os.environ['ARX_ISAAC_GPU']='4'
from export.session import ManipulationSession
version=sys.argv[1];root=(P/'candidates' if version=='candidate' else P/'baseline_scenes')/'runs/pi05_aligned_water_room_test1/episode_000000'
s=ManipulationSession(root).start()
from pxr import UsdGeom,UsdPhysics,PhysxSchema
from isaacsim.core.prims import RigidPrim
body=s.stage.GetPrimAtPath('/PlacedRobot/Bodies/kettle');PhysxSchema.PhysxRigidBodyAPI.Apply(body).CreateDisableGravityAttr(True)
v=RigidPrim('/PlacedRobot/Bodies/kettle',name='flow_fixture');v.initialize();pos,q=v.get_world_poses();p0=pos[0].copy();q0=q[0].copy();R0=Rotation.from_quat(q0[[1,2,3,0]])
particles=s.stage.GetPrimAtPath(s._particle_resets[0][0]['particles_prim']);attr=UsdGeom.PointInstancer(particles).GetPositionsAttr();ptworld=np.array(UsdGeom.Xformable(particles).ComputeLocalToWorldTransform(0)).T
N=len(attr.Get());escaped=np.zeros(N,bool);spout=np.zeros(N,bool);other=np.zeros(N,bool);rows=[];exits=[]
for step in range(2400):
 t=step/300;lift=min(t,1)*.2;angle=np.clip((t-1)/2,0,1)*110
 rot=R0*Rotation.from_euler('y',angle,degrees=True);qq=rot.as_quat();pp=p0+np.array([0,0,lift]);v.set_linear_velocities(np.array([[0.,0.,.2 if t<1 else 0.]]));v.set_angular_velocities(np.array([R0.apply([0,np.deg2rad(55) if 1<=t<3 else 0,0])]))
 s.world.step(render=False)
 if True:
  actualp,actualq=v.get_world_poses();pp=actualp[0];aq=actualq[0];rot=Rotation.from_quat(aq[[1,2,3,0]])
  pts=np.c_[np.array(attr.Get()),np.ones(N)]@ptworld.T;local=(pts[:,:3]-pp)@rot.as_matrix();outside=(local[:,0]>.100)|(local[:,0]<-.100)|(abs(local[:,1])>.048)|(local[:,2]>.071)|(local[:,2]<-.070)
  new=outside&~escaped
  exits.extend([{'step':step,'local':point.tolist()} for point in local[new]])
  via=(local[:,0]>.08)&(abs(local[:,1])<.025)&(local[:,2]>.005);spout|=new&via;other|=new&~via;escaped|=new
  if step%300==0:rows.append({'t':t,'angle_deg':float(angle),'escaped':int(escaped.sum()),'spout_exit':int(spout.sum()),'other_exit':int(other.sum())});print(rows[-1],flush=True)
r={'version':version,'particles':N,'escaped':int(escaped.sum()),'spout_exit':int(spout.sum()),'other_exit':int(other.sum()),'rows':rows,'exits':exits,'note':'Velocity-driven dynamic fixture lift and 110degree tilt, not a manipulation-controller success test. First exits use a conservative vessel bounding envelope and spout region; classify exact paths separately.'}
np.savez_compressed(P/(version+'-flow-particles.npz'),local=local,escaped=escaped,spout=spout,other=other)
(P/(version+'-flow.json')).write_text(json.dumps(r,indent=2));s.close()
