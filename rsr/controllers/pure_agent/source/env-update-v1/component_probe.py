import os,json
os.environ['ARX_ISAAC_GPU']='7'
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'active_gpu':7,'physics_gpu':7,'multi_gpu':False})
from pxr import Usd,UsdGeom
import numpy as np,trimesh
from pathlib import Path
s=Usd.Stage.Open('/opt/zetta-rsr/code/rax/artifacts/whole-robot-colliders-v1/episode/scene.usd');rows=[]
for path in ['left_link4','left_link6','right_link14','base_link','lift_1','h_link2_1']:
 p=s.GetPrimAtPath('/PlacedRobot/Bodies/'+path+'/visual')
 if not p or not p.IsA(UsdGeom.Mesh):continue
 m=UsdGeom.Mesh(p);ids=list(m.GetFaceVertexIndicesAttr().Get());counts=list(m.GetFaceVertexCountsAttr().Get());faces=[];i=0
 for n in counts:
  a=ids[i:i+n];i+=n;faces.extend([[a[0],a[j],a[j+1]] for j in range(1,n-1)])
 mesh=trimesh.Trimesh(np.array(m.GetPointsAttr().Get()),faces,process=True);parts=mesh.split(only_watertight=False)
 rows.append({'link':path,'parts':len(parts),'faces':len(faces),'largest':[len(x.faces) for x in sorted(parts,key=lambda x:-len(x.faces))[:20]]})
print(rows,flush=True);Path('/opt/zetta-rsr/code/rax/artifacts/env-update-v1/components.json').write_text(json.dumps(rows,indent=2));app.close()
