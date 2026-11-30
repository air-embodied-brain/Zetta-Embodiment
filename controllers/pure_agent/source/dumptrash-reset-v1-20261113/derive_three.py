import json, shutil, hashlib
from pathlib import Path
from pxr import Usd, UsdGeom, Gf
root=Path.cwd().parent
source=root/'episode_000000'
variants={'default':{},'spread':{'paper_02':(.018,.028,0),'paper_03':(.020,.015,0)},'near':{'paper_01':(.008,-.012,0),'paper_02':(-.014,.018,0),'paper_03':(-.017,-.012,0)}}
for tag,delta in variants.items():
 dst=root/'three-paper'/tag
 if dst.exists(): continue
 shutil.copytree(source,dst,ignore=shutil.ignore_patterns('CAMPAIGN.md','offline_dumptrash.py','validate_offline.py','OFFLINE_CRITERION_TESTS.txt'))
 scene=json.loads((dst/'isaacsim.json').read_text()); task=json.loads((dst/'task.yaml').read_text())
 for name,d in delta.items():
  p=scene['task_object_prims'][name]; pose=scene['initial_object_poses'][p]; pose['position']=[a+b for a,b in zip(pose['position'],d)]
 stagepath=dst/scene['stage']; stage=Usd.Stage.Open(str(stagepath))
 for name,d in delta.items():
  prim=stage.GetPrimAtPath(scene['task_object_prims'][name]); xf=UsdGeom.Xformable(prim)
  op=xf.MakeMatrixXform(); m=xf.GetLocalTransformation(); pos=scene['initial_object_poses'][str(prim.GetPath())]['position']; m.SetTranslateOnly(Gf.Vec3d(*pos)); op.Set(m)
 if delta: stage.GetRootLayer().Save()
 task['instruction']='Use the left gripper to dispose of all three distinct crumpled table papers in the floor bin. Release each inside and end with open jaws clear of the bin.'
 task['name']='DumpTrashThree'; task['max_steps']=2600
 for name,data in [('isaacsim.json',scene),('task.yaml',task)]: (dst/name).write_text(json.dumps(data,indent=2)+'\n')
 (dst/'TASK.md').write_text(task['instruction']+'\n')
 (dst/'THREE_PAPER_CONTRACT.json').write_text(json.dumps({'source_episode':str(source),'layout':tag,'object_deltas_m':delta,'targets':[scene['task_object_prims'][n] for n in ['paper_01','paper_02','paper_03']], 'destination':scene['task_object_prims']['floor_bin'],'max_steps':2600,'budget_basis':'3 times 410 steps plus bounded regrasp/viewpoint margin; on-demand physics'},indent=2)+'\n')
 (dst/'RAX_DERIVED_SHA256SUMS').write_text(''.join(f'{hashlib.sha256((dst/n).read_bytes()).hexdigest()}  {n}\n' for n in ['isaacsim.json','task.yaml',scene['stage'],'robot_config.json','robot_profile.json','calibration/lift_camera_v2.json','THREE_PAPER_CONTRACT.json']))
 print(dst)
