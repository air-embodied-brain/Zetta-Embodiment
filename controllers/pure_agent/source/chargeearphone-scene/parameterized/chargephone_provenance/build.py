from pathlib import Path
import json,shutil,math,numpy as np
import os
os.environ['OMNI_KIT_ACCEPT_EULA']='Y';os.environ['ISAACSIM_ACCEPT_EULA']='Y'
from isaacsim import SimulationApp
app=SimulationApp({'headless':True})
try:
 from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Gf,Sdf,PhysxSchema
 source=Path('/opt/zetta-rsr/scenes/laptop/episode000')
 dest=source.parents[1]/'pi05_aligned_charge_phone_room_test1/episode_000000'
 shutil.copytree(source,dest,dirs_exist_ok=True)
 stage=Usd.Stage.Open(str(dest/'scene.usd'));stage.SetEditTarget(stage.GetRootLayer())
 paths=[str(p.GetPath()) for p in stage.Traverse() if 'laptop' in str(p.GetPath()).lower() or p.GetName()=='lid_hinge']
 for path in sorted(paths,key=len,reverse=True):stage.GetPrimAtPath(path).SetActive(False)
 bbox=UsdGeom.BBoxCache(0,[UsdGeom.Tokens.default_,UsdGeom.Tokens.render,UsdGeom.Tokens.proxy]);desk=bbox.ComputeWorldBound(stage.GetPrimAtPath('/Room/Room/desk')).ComputeAlignedRange();print('DESK',desk)
 # Surface authority: laptop base started on this surface; desk bound verified in render.
 z=float(desk.GetMax()[2]);print('TABLE_TOP',z)
 from scipy.spatial.transform import Rotation
 cfg=json.loads((dest/'isaacsim.json').read_text());base=cfg['initial_robot_pose'];q=base['quaternion_wxyz'];R=Rotation.from_quat([q[1],q[2],q[3],q[0]]).as_matrix()@np.diag([-1,-1,1]);origin=np.array(base['position_m'])
 # Charger local x=robot right, y=away, z=up.
 C=np.column_stack([-R[:,1],R[:,0],np.array([0,0,1])]);cq=Rotation.from_matrix(C).as_quat();cq=Gf.Quatd(float(cq[3]),Gf.Vec3d(*cq[:3]))
 def mat(name,color,friction=.6):
  m=UsdShade.Material.Define(stage,'/ChargeMaterials/'+name);shader=UsdShade.Shader.Define(stage,str(m.GetPath())+'/Preview');shader.CreateIdAttr('UsdPreviewSurface');shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color));shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.35);m.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface');pm=UsdPhysics.MaterialAPI.Apply(m.GetPrim());pm.CreateStaticFrictionAttr(friction);pm.CreateDynamicFrictionAttr(friction*.8);pm.CreateRestitutionAttr(0);return m
 white=mat('charger_white',(.78,.8,.78));grey=mat('right_pad',(.32,.35,.34));edge=mat('phone_metal',(.65,.57,.42));black=mat('screen',(.015,.025,.035),.5)
 def root(path,basepos,mass):
  x=UsdGeom.Xform.Define(stage,path);x.SetResetXformStack(True);x.AddTranslateOp().Set(Gf.Vec3d(*basepos));x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(cq);UsdPhysics.RigidBodyAPI.Apply(x.GetPrim());UsdPhysics.MassAPI.Apply(x.GetPrim()).CreateMassAttr(mass);return x
 phonepos=origin+R@np.array([.62,.02,0]);phonepos[2]=z+.006
 standpos=origin+R@np.array([.77,-.02,0]);standpos[2]=z
 phone=root('/ChargePhone/phone',phonepos,.21);charger=root('/ChargePhone/charger',standpos,.55)
 def box(path,size,pos,material,rx=0,collision=True):
  b=UsdGeom.Cube.Define(stage,path);b.CreateSizeAttr(1);b.AddTranslateOp().Set(Gf.Vec3d(*pos));b.AddRotateXOp().Set(rx);b.AddScaleOp().Set(Gf.Vec3d(*size));UsdShade.MaterialBindingAPI.Apply(b.GetPrim()).Bind(material)
  if collision:
   UsdPhysics.CollisionAPI.Apply(b.GetPrim());a=PhysxSchema.PhysxCollisionAPI.Apply(b.GetPrim());a.CreateContactOffsetAttr(.001);a.CreateRestOffsetAttr(0)
  return b
 # Rounded perimeter phone mesh, bevelled top/bottom rings, convex collision.
 verts=[];rings=[(-.004,.003),(-.003,.0),(.003,.0),(.004,.003)]
 for zz,inset in rings:
  for cx,cy,start in [(.035-.008,.075-.008,0),(-.035+.008,.075-.008,90),(-.035+.008,-.075+.008,180),(.035-.008,-.075+.008,270)]:
   for angle in np.linspace(start,start+90,9):
    a=math.radians(angle);verts.append((cx+(.008-inset)*math.cos(a),cy+(.008-inset)*math.sin(a),zz))
 n=36;faces=[list(range(n-1,-1,-1)),list(range(3*n,4*n))]
 for j in range(3):
  for i in range(n):faces.append([j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i])
 m=UsdGeom.Mesh.Define(stage,str(phone.GetPath())+'/body');m.CreatePointsAttr(verts);m.CreateFaceVertexCountsAttr([len(f) for f in faces]);m.CreateFaceVertexIndicesAttr([i for f in faces for i in f]);m.CreateSubdivisionSchemeAttr('none');UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(edge);UsdPhysics.CollisionAPI.Apply(m.GetPrim());UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr('convexHull')
 import cv2
 assets=dest/'assets';assets.mkdir(exist_ok=True)
 cap=cv2.VideoCapture('/opt/zetta-rsr/code/rax/artifacts/chargephone-scene/cameras/head/rgb-00000.mp4');ok,img=cap.read();cap.release();assert ok
 M=cv2.getPerspectiveTransform(np.float32([[383,263],[451,254],[500,405],[413,418]]),np.float32([[0,0],[255,0],[255,511],[0,511]]));cv2.imwrite(str(assets/'phone-screen.png'),cv2.warpPerspective(img,M,(256,512)))
 screen=UsdGeom.Mesh.Define(stage,str(phone.GetPath())+'/screen');screen.CreatePointsAttr([(-.0315,-.0695,.0042),(.0315,-.0695,.0042),(.0315,.0695,.0042),(-.0315,.0695,.0042)]);screen.CreateFaceVertexCountsAttr([4]);screen.CreateFaceVertexIndicesAttr([0,1,2,3]);screen.CreateSubdivisionSchemeAttr('none')
 UsdGeom.PrimvarsAPI(screen).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.vertex).Set([(0,0),(1,0),(1,1),(0,1)])
 tex=UsdShade.Shader.Define(stage,'/ChargeMaterials/screen/Texture');tex.CreateIdAttr('UsdUVTexture');tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath('assets/phone-screen.png'));tex.CreateOutput('rgb',Sdf.ValueTypeNames.Float3)
 uv=UsdShade.Shader.Define(stage,'/ChargeMaterials/screen/UV');uv.CreateIdAttr('UsdPrimvarReader_float2');uv.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st');tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result')
 shader=UsdShade.Shader(stage.GetPrimAtPath('/ChargeMaterials/screen/Preview'));shader.GetInput('diffuseColor').ConnectToSource(tex.ConnectableAPI(),'rgb');UsdShade.MaterialBindingAPI.Apply(screen.GetPrim()).Bind(black)
 box(str(charger.GetPath())+'/base',(.165,.085,.012),(0,0,.006),white)
 box(str(charger.GetPath())+'/back',(.16,.012,.14),(0,.025,.082),white,-10)
 box(str(charger.GetPath())+'/lip',(.16,.009,.014),(0,-.026,.019),white)
 box(str(charger.GetPath())+'/right_pad',(.062,.002,.065),(.044,.006,.105),grey,-10,False)
 # Shelf supports phone lower edge; open air between shelf, lip and back remains unfilled.
 box(str(charger.GetPath())+'/shelf',(.16,.044,.008),(0,-.005,.018),white)
 stage.GetRootLayer().Save()
 cfg['target_prim']=str(phone.GetPath());cfg['task_articulations']=[];cfg['task_object_prims']={'phone':str(phone.GetPath()),'charger':str(charger.GetPath())};cfg['object_prims']=[str(phone.GetPath()),str(charger.GetPath())];cfg['initial_object_poses']={}
 (dest/'isaacsim.json').write_text(json.dumps(cfg,indent=2))
 task=json.loads((dest/'task.yaml').read_text());task.update(name='charge_phone',display_name='ChargePhone',instruction='Lift the phone, then place it portrait-upright firmly on the left panel of the wireless charging stand. Release it and move the gripper clear.');task['success']={'evaluator':'charge_phone_progress_v1','parameters':{'phone_prim':str(phone.GetPath()),'charger_prim':str(charger.GetPath()),'lift_m':.04,'left_center_x_m':-.04,'position_tolerance_m':.025,'still_seconds':1.0}};(dest/'task.yaml').write_text(json.dumps(task,indent=2))
 contract={'schema_version':'arx.scene_parameterization.v1','task_relevant_objects':['phone','charger'],'objects':{k:{'prim_paths':[v],'translate_axes':['x','y'],'rotate_axes':['z'],'attached_objects':[]} for k,v in cfg['task_object_prims'].items()}};contract['objects']['table']={'prim_paths':['/Room/Room/desk'],'translate_axes':[],'rotate_axes':[],'attached_objects':['phone','charger']};(dest/'parameterization.json').write_text(json.dumps(contract,indent=2))
 (dest/'BUILD_STATUS.json').write_text(json.dumps({'status':'candidate_unvalidated','table_top_m':z,'phone_size_m':[.07,.15,.008],'dimensions_source':'visual estimate, not registered-depth measurement','friction_source':'initial physically plausible hypothesis; pending probe'},indent=2));print('BUILT',dest)
finally:app.close()
