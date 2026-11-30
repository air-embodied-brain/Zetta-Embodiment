from pathlib import Path
import os,json,numpy as np,trimesh
P=Path(__file__).parent;os.environ['OMNI_KIT_ACCEPT_EULA']='Y'
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'active_gpu':3,'physics_gpu':3,'multi_gpu':False})
from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicSphere
from isaacsim.core.prims import RigidPrim
from pxr import UsdGeom,UsdPhysics,Vt,Gf,PhysxSchema
world=World(physics_dt=1/300,rendering_dt=1/60);world.get_physics_context().set_gravity(0);world.get_physics_context().enable_gpu_dynamics(True);world.get_physics_context().set_broadphase_type('GPU')
stage=world.stage;rigs=[]
for target in ['kettle','right_link17','right_link18','cup_red']:
 for version in ['baseline','candidate']:
  offset=np.array([len(rigs)*.5,0.,0.]);path='/Rig'+str(len(rigs));root=UsdGeom.Xform.Define(stage,path);root.AddTranslateOp().Set(Gf.Vec3d(*offset))
  if version=='baseline' or target=='cup_red':parts=trimesh.load(P/(target+'-colliders.ply'),process=True).split(only_watertight=False)
  else:parts=[trimesh.load(f,process=False) for f in sorted((P/('kettle_meshes' if target=='kettle' else 'finger_meshes')).glob(target+'_*.ply'))]
  for i,m in enumerate(parts):
   u=UsdGeom.Mesh.Define(stage,path+'/part'+str(i));u.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.array(m.vertices,dtype=np.float32)));u.CreateFaceVertexCountsAttr([3]*len(m.faces));u.CreateFaceVertexIndicesAttr(m.faces.reshape(-1).tolist());UsdPhysics.CollisionAPI.Apply(u.GetPrim());UsdPhysics.MeshCollisionAPI.Apply(u.GetPrim()).CreateApproximationAttr('convexHull');api=PhysxSchema.PhysxCollisionAPI.Apply(u.GetPrim());api.CreateContactOffsetAttr(.001);api.CreateRestOffsetAttr(0.)
  rigs.append((target,version,offset))
ball=world.scene.add(DynamicSphere('/Probe',radius=.003,mass=.05,position=np.array([0.,0.,1.])))
view=world.scene.add(RigidPrim('/Probe',name='contact_view',track_contact_forces=True,max_contact_count=4096))
world.reset();report=[]
for target,version,offset in rigs:
 v=trimesh.load(P/(target+'-visual.ply'),process=True)
 if target=='kettle':probes=[('lid',[.02,0,.10],[0,0,-1]),('side',[0,.08,0],[0,-1,0])]
 elif target=='cup_red':probes=[('rim',[.035,0,.15],[0,0,-1])]
 elif target=='right_link17':probes=[('jaw',[.05,.065,.075],[0,0,-1]),('pad',[.04,.10,.02],[-1,0,0])]
 else:probes=[('jaw',[.035,-.07,.075],[0,0,-1]),('pad',[.025,-.10,-.01],[-1,0,0])]
 if target.startswith('right_link'):
  comp=max(v.split(),key=lambda c:c.area);face=int(np.argmax(comp.area_faces));n=comp.face_normals[face];p=comp.triangles_center[face];probes[0]=('jaw',(p+n*.04).tolist(),(-n).tolist())
 for label,origin,direction in probes:
  origin=np.array(origin);direction=np.array(direction,dtype=float);hit,_,_=v.ray.intersects_location([origin],[direction],multiple_hits=True)
  if not len(hit):report.append({'target':target,'version':version,'probe':label,'error':'reference ray misses'});continue
  distance=min((hit-origin)@direction);expected=distance-.003
  for speed in [.05,.25]:
   ball.set_world_pose(position=origin+offset);ball.set_linear_velocity(direction*speed);ball.set_angular_velocity(np.zeros(3));deep=0;maxdepth=0;maxforce=0;travel=[]
   for step in range(int((distance/speed+.3)*300)):
    world.step(render=False);position,_=ball.get_world_pose();t=float((position-offset-origin)@direction);penetration=max(0,t-expected);maxdepth=max(maxdepth,penetration);deep+=int(penetration>.002);force=view.get_net_contact_forces(dt=1/300);maxforce=max(maxforce,float(np.linalg.norm(force)));travel.append(t)
   report.append({'target':target,'version':version,'probe':label,'speed_m_s':speed,'reference_contact_travel_m':float(expected),'max_penetration_m':maxdepth,'duration_over_2mm_s':deep/300,'peak_contact_force_N':maxforce,'final_travel_m':travel[-1],'tunnelled':bool(max(travel)>distance+.006)});print(report[-1],flush=True)
(P/'contact-probes.json').write_text(json.dumps(report,indent=2));app.close()
