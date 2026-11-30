import os,sys,json,shutil,hashlib
from pathlib import Path
ROOT=Path('/opt/zetta-rsr/code/Agentic-Embodied');WORK=Path('/opt/zetta-rsr/code/rax/artifacts/layout-rebase-v1')
WORK.mkdir(exist_ok=True)
for key in ('HOME','XDG_CACHE_HOME','XDG_DATA_HOME','XDG_CONFIG_HOME','TMPDIR'):
 p=WORK/key.lower();p.mkdir(exist_ok=True);os.environ[key]=str(p)
os.environ['OMNI_KIT_ACCEPT_EULA']='Y';os.environ['ISAACSIM_ACCEPT_EULA']='Y'
sys.path.insert(0,str(ROOT))
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'active_gpu':0,'physics_gpu':0,'multi_gpu':False})
try:
 import numpy as np
 from pxr import Usd,UsdGeom
 from export.layout_rebase import rebase_task_layout,placement_delta,transform_points
 from export.robot_scene import matrix
 from export.parameterize import _refresh_checksums
 reports={}
 for name in ('laptop','water','pen'):
  source=ROOT/f'runs/pi05_aligned_{name}_room_test1/episode_000000';out=WORK/'prepared'/name
  old=Path('/opt/zetta-rsr/code/rax/artifacts/robot-config-v1/originals')/name
  original=json.loads((old/'isaacsim.json').read_text());current=json.loads((source/'isaacsim.json').read_text())
  if out.exists():raise FileExistsError(out)
  shutil.copytree(source,out)
  report=rebase_task_layout(out,original['initial_robot_pose'],current['initial_robot_pose'])
  old_stage=Usd.Stage.Open(str(old/'scene.usd'));before=Usd.Stage.Open(str(source/'scene.usd'));after=Usd.Stage.Open(str(out/'scene.usd'))
  B0=matrix(**{'position':original['initial_robot_pose']['position_m'],'quaternion':original['initial_robot_pose']['quaternion_wxyz']})
  B1=matrix(current['initial_robot_pose']['position_m'],current['initial_robot_pose']['quaternion_wxyz'])
  def world(stage,path):return np.asarray(UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0)).T
  errors={}
  for path in report['task_prims']:
   # Also proves the previous migration left task coordinates unchanged.
   np.testing.assert_allclose(world(before,path),world(old_stage,path),atol=1e-9,rtol=0)
   error=float(np.max(np.abs(np.linalg.inv(B0)@world(old_stage,path)-np.linalg.inv(B1)@world(after,path))))
   assert error<1e-9,(name,path,error)
   errors[path]=error
  roles=json.loads((source/'scene_roles.json').read_text())['roles']
  for group in ('robot','supports','background'):
   for path in roles[group]:
    prim=before.GetPrimAtPath(path)
    if UsdGeom.Xformable(prim):np.testing.assert_allclose(world(before,path),world(after,path),atol=0,rtol=0)
  with np.load(source/'reset_state.npz',allow_pickle=False) as a,np.load(out/'reset_state.npz',allow_pickle=False) as b:
   for k in a.files:
    if k.startswith(('robot_','task_joint_')):np.testing.assert_array_equal(a[k],b[k])
  for fluid in current.get('particle_fluids',[]):
   with np.load(source/fluid['reset_file'],allow_pickle=False) as a,np.load(out/fluid['reset_file'],allow_pickle=False) as b:
    original_base=transform_points(a['positions'].astype(float),np.linalg.inv(B0))
    new_base=transform_points(b['positions'].astype(float),np.linalg.inv(B1))
    error=float(np.max(np.abs(original_base-new_base)));assert error<1e-6,error
    report['particle_base_error_m']=error
  report['relative_pose_errors']=errors
  _refresh_checksums(out)
  reports[name]=report
 (WORK/'validation.json').write_text(json.dumps(reports,indent=2)+'\n')
 print('PREPARED_VALIDATED',flush=True)
finally:app.close()
