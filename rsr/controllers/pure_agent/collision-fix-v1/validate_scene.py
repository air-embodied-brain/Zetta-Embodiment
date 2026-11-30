from pathlib import Path
import sys,os,json,time,numpy as np
P=Path(__file__).parent;sys.path.insert(0,'/opt/zetta-rsr/code/Agentic-Embodied');os.environ['ARX_ISAAC_GPU']='3'
from export.session import ManipulationSession
from PIL import Image
task=sys.argv[1];source=sys.argv[2] if len(sys.argv)>2 else 'candidate'
root=(P/'candidates' if source=='candidate' else P/'baseline_scenes')/('runs/pi05_aligned_'+task+'_room_test1/episode_000000')
s=ManipulationSession(root);t=time.time();s.start()
from pxr import UsdGeom
r={'task':task,'source':source,'startup_s':time.time()-t,'frames':[]}
for count in [0,300,1200]:
 for _ in range(count):s.world.step(render=False)
 s.world.render()
 poses={name:np.array(UsdGeom.Xformable(s.stage.GetPrimAtPath('/PlacedRobot/Bodies/'+name)).ComputeLocalToWorldTransform(0)).T.tolist() for name in ['right_link17','right_link18']+(['kettle','cup_red'] if task=='water' else [])}
 obs=s.observe();print('OBS_KEYS',obs.keys(),flush=True)
 entry={'steps':count,'poses':poses,'evaluation':s.evaluate(),'cameras':{k:{'world_from_camera_usd':np.array(UsdGeom.Xformable(s.stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0)).T.tolist(),'geometry':s.camera_geometry.get(k)} for k,path in s.config['camera_prims'].items()}}
 if task=='water':
  prim=s.stage.GetPrimAtPath(s._particle_resets[0][0]['particles_prim']);particles=UsdGeom.PointInstancer(prim);points=np.array(particles.GetPositionsAttr().Get());matrix=np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)).T;worldpoints=np.c_[points,np.ones(len(points))]@matrix.T;local=worldpoints@np.linalg.inv(np.array(poses['kettle'])).T
  entry['fluid']={'count':len(points),'finite':bool(np.isfinite(points).all()),'within_vessel_bounds_fraction':float(np.mean((abs(local[:,0])<.08)&(abs(local[:,1])<.047)&(local[:,2]>-.068)&(local[:,2]<.07))),'below_table_fraction':float(np.mean(worldpoints[:,2]<.80))}
 r['frames'].append(entry)
 if count==0:
  for k,v in obs.get('rgb',{}).items():
   if isinstance(v,np.ndarray) and v.ndim==3 and v.shape[-1] in [3,4]:Image.fromarray(v.astype('uint8')).save(P/(source+'-'+task+'-'+k+'.png'))
(P/(source+'-'+task+'-runtime.json')).write_text(json.dumps(r,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)))
print('DONE',task,source,flush=True);s.close()
