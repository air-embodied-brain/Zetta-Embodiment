"""ChargePhone geometric placement score; does not simulate electrical charging."""
from dataclasses import dataclass
import numpy as np
@dataclass
class Result:
 success: bool
 progress: float
 phone_lifted: bool
 supported_left: bool
 released: bool
 still_seconds: float
 charger_contact_points: int
 finger_contact_points: int
 local_position_m: list
 linear_speed_m_s: float
 angular_speed_rad_s: float
class ChargePhoneEvaluator:
 def __init__(self,p,dt):self.p=p;self.dt=dt;self.reset(0)
 def reset(self,z):self.initial_z=z;self.lifted=False;self.hold=0
 def evaluate(self,*,z,local,up,contacts,fingers,linear,angular,update_hold):
  if update_hold:self.lifted=self.lifted or z-self.initial_z>=self.p.get('lift_m',.04)
  # Portrait phone long axis local +Y should align with upright back support.
  region=abs(local[0]-self.p.get('left_center_x_m',-.04))<=self.p.get('position_tolerance_m',.025) and -.025<local[1]<.019 and .017<local[2]-.075*up<.030
  supported=bool(region and up>.9 and contacts>=2)
  released=fingers==0
  stable=supported and released and linear<.01 and angular<.1
  if update_hold:self.hold=self.hold+self.dt if stable else 0
  success=bool(self.lifted and stable and self.hold>=self.p.get('still_seconds',1))
  return Result(success,.5*int(self.lifted)+.5*int(success),self.lifted,supported,released,self.hold,int(contacts),int(fingers),list(map(float,local)),float(linear),float(angular))

def measure(s,update_hold):
 view=s._charge_view
 poses,quats=view.get_world_poses();velocity=np.asarray(view.get_velocities())[0]
 from scipy.spatial.transform import Rotation
 p=s.task['success']['parameters'];charger=s._world_matrix(s.stage.GetPrimAtPath(p['charger_prim']),'charger')
 local=(np.r_[poses[0],1]@np.linalg.inv(charger))[:3]
 q=quats[0];rot=Rotation.from_quat([q[1],q[2],q[3],q[0]]).as_matrix();up=rot[2,1]
 data=view.get_contact_force_data(dt=float(s.config['physics_dt']));count=np.asarray(data[4]).reshape(-1)
 return s._progress_evaluator.evaluate(z=float(poses[0,2]),local=local,up=float(up),contacts=int(count[0]),fingers=int(count[1:].sum()),linear=float(np.linalg.norm(velocity[:3])),angular=float(np.linalg.norm(velocity[3:])),update_hold=update_hold)
