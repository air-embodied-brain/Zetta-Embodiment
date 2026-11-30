from pathlib import Path
import os,json,shutil,math,numpy as np
os.environ['OMNI_KIT_ACCEPT_EULA']='Y';os.environ['ISAACSIM_ACCEPT_EULA']='Y'
from isaacsim import SimulationApp
app=SimulationApp({'headless':True})
try:
 from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,PhysxSchema,Gf,Sdf
 from scipy.spatial.transform import Rotation
 source=Path('/opt/zetta-rsr/code/Agentic-Embodied/runs/pi05_aligned_charge_phone_room_test1/episode_000000');dest=source.parents[1]/'pi05_aligned_charge_earphone_room_test1/episode_000000'
 if dest.exists():raise RuntimeError('Destination exists; inspect before rebuilding')
 shutil.copytree(source,dest);(dest/'validation').rename(dest/'chargephone_provenance');(dest/'validation').mkdir()
 stage=Usd.Stage.Open(str(dest/'scene.usd'));stage.SetEditTarget(stage.GetRootLayer())
 ch=np.array(UsdGeom.Xformable(stage.GetPrimAtPath('/ChargePhone/charger')).ComputeLocalToWorldTransform(0));C=ch[:3,:3].T
 def pose(path,local,rotation):
  xf=UsdGeom.Xformable(stage.GetPrimAtPath(path));M=np.eye(4);M[:3,:3]=C@rotation;M[:3,3]=(np.r_[local,1]@ch)[:3];xf.MakeMatrixXform().Set(Gf.Matrix4d(M.T.tolist()));xf.SetResetXformStack(True)
 pose('/ChargePhone/phone',[-.04,.0068,.094],Rotation.from_euler('x',80,degrees=True).as_matrix())
 case='/ChargeEarphone/case';x=UsdGeom.Xform.Define(stage,case);pose(case,[.04,-.14,.013],np.eye(3));UsdPhysics.RigidBodyAPI.Apply(x.GetPrim());UsdPhysics.MassAPI.Apply(x.GetPrim()).CreateMassAttr(.065)
 material=UsdShade.Material.Define(stage,'/ChargeMaterials/earphone_silicone');sh=UsdShade.Shader.Define(stage,str(material.GetPath())+'/Preview');sh.CreateIdAttr('UsdPreviewSurface');sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.02,.045,.04));sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.85);material.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface');pm=UsdPhysics.MaterialAPI.Apply(material.GetPrim());pm.CreateStaticFrictionAttr(.7);pm.CreateDynamicFrictionAttr(.56);pm.CreateRestitutionAttr(0)
 vertices=[]
 for z,inset in [(-.0125,.005),(-.008,0),(.008,0),(.0125,.005)]:
  for cx,cy,start in [(.026-.009,.025-.009,0),(-.026+.009,.025-.009,90),(-.026+.009,-.025+.009,180),(.026-.009,-.025+.009,270)]:
   for a in np.linspace(start,start+90,13):
    a=math.radians(a);vertices.append((cx+(.009-inset)*math.cos(a),cy+(.009-inset)*math.sin(a),z))
 n=52;faces=[list(range(n-1,-1,-1)),list(range(3*n,4*n))]
 for j in range(3):
  for i in range(n):faces.append([j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i])
 mesh=UsdGeom.Mesh.Define(stage,case+'/shell');mesh.CreatePointsAttr(vertices);mesh.CreateFaceVertexCountsAttr([len(f) for f in faces]);mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f]);mesh.CreateSubdivisionSchemeAttr('none');UsdPhysics.CollisionAPI.Apply(mesh.GetPrim());UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull');pc=PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim());pc.CreateContactOffsetAttr(.001);pc.CreateRestOffsetAttr(0);UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
 # Procedural pebble texture preserves observed dark silicone appearance; not physical grooves.
 import cv2
 rng=np.random.default_rng(3);noise=cv2.GaussianBlur(rng.normal(0,1,(256,256)).astype(np.float32),(3,3),0);tex=np.clip(np.array([25,34,28])[None,None,:]+noise[:,:,None]*12,0,255).astype(np.uint8);cv2.imwrite(str(dest/'assets/earphone-silicone.png'),tex)
 UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.vertex).Set([((v[0]+.026)/.052,(v[1]+.025)/.05) for v in vertices])
 uv=UsdShade.Shader.Define(stage,str(material.GetPath())+'/UV');uv.CreateIdAttr('UsdPrimvarReader_float2');uv.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st');tx=UsdShade.Shader.Define(stage,str(material.GetPath())+'/Texture');tx.CreateIdAttr('UsdUVTexture');tx.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath('assets/earphone-silicone.png'));tx.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result');tx.CreateOutput('rgb',Sdf.ValueTypeNames.Float3);sh.GetInput('diffuseColor').ConnectToSource(tx.ConnectableAPI(),'rgb')
 # Lid seam on broad front face, cosmetic and recessed in appearance.
 seam=UsdGeom.Cube.Define(stage,case+'/lid_seam');seam.CreateSizeAttr(1);seam.AddTranslateOp().Set(Gf.Vec3d(0,.007,.0126));seam.AddScaleOp().Set(Gf.Vec3d(.038,.00065,.00015));UsdShade.MaterialBindingAPI.Apply(seam.GetPrim()).Bind(UsdShade.Material(stage.GetPrimAtPath('/ChargeMaterials/screen')))
 stage.GetRootLayer().Save()
 cfg=json.loads((dest/'isaacsim.json').read_text());cfg['target_prim']=case;cfg['object_prims']=[case,'/ChargePhone/charger','/ChargePhone/phone'];cfg['task_object_prims']={'earphone':case,'charger':'/ChargePhone/charger','phone':'/ChargePhone/phone'};(dest/'isaacsim.json').write_text(json.dumps(cfg,indent=2))
 task=json.loads((dest/'task.yaml').read_text());task.update(name='charge_earphone',display_name='ChargeEarphone',instruction='Lift the earphone charging case, then place it upright and firmly on the right lower shelf of the charging rack below the grey pad. Release the case.');task['success']={'evaluator':'charge_earphone_progress_v1','parameters':{'earphone_prim':case,'charger_prim':'/ChargePhone/charger','lift_m':.035,'still_seconds':1.0}};task['starting_scenes']={'selection':'explicit','default_scene_id':'charge_earphone_room_v1','allowed_scene_ids':['charge_earphone_room_v1']};(dest/'task.yaml').write_text(json.dumps(task,indent=2))
 contract={'schema_version':'arx.scene_parameterization.v1','task_relevant_objects':['earphone','charger'],'objects':{'earphone':{'prim_paths':[case],'translate_axes':['x','y'],'rotate_axes':['z'],'attached_objects':[]},'charger':{'prim_paths':['/ChargePhone/charger'],'translate_axes':['x','y'],'rotate_axes':['z'],'attached_objects':['phone']},'phone':{'prim_paths':['/ChargePhone/phone'],'translate_axes':[],'rotate_axes':[],'attached_objects':[]},'table':{'prim_paths':['/Room/Room/desk'],'translate_axes':[],'rotate_axes':[],'attached_objects':['earphone','charger']}}};(dest/'parameterization.json').write_text(json.dumps(contract,indent=2));(dest/'BUILD_STATUS.json').write_text(json.dumps({'status':'candidate_unvalidated'}));print('BUILT',dest,flush=True)
finally:app.close()
