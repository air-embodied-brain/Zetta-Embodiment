import sys,json,hashlib
from pathlib import Path
from pxr import Usd,UsdGeom,Gf
root=Path.cwd();folder=Path(sys.argv[1]);draw=json.loads((folder/'draw.json').read_text());source=root/'fresh'/draw['fitting_source']/'episode_000000';scene=folder/'episode_000000';cfg=json.loads((scene/'isaacsim.json').read_text());oldcfg=json.loads((source/'isaacsim.json').read_text());source_stage=Usd.Stage.Open(str((source/'scene.usd').resolve()));prim_path='/PlacedRobot/Bodies/earphone';prim=source_stage.GetPrimAtPath(prim_path);cache=UsdGeom.XformCache();world=cache.GetLocalToWorldTransform(prim);parent=cache.GetParentToWorldTransform(prim)
def pose(x):
 q=x['quaternion_wxyz'];m=Gf.Matrix4d().SetRotate(Gf.Quatd(q[0],Gf.Vec3d(*q[1:])));m.SetTranslateOnly(Gf.Vec3d(*x['position']));return m
delta=pose(oldcfg['initial_object_poses'][prim_path]).GetInverse()*pose(cfg['initial_object_poses'][prim_path]);desired=world*delta;reset=UsdGeom.Xformable(prim).GetResetXformStack();local=desired if reset else desired*parent.GetInverse()
layer_path=scene/'reset_override.usda';stage=Usd.Stage.CreateNew(str(layer_path));stage.GetRootLayer().subLayerPaths=[str((source/'scene.usd').resolve())]
for key in ['metersPerUnit','upAxis','timeCodesPerSecond','framesPerSecond','startTimeCode','endTimeCode']:
 if source_stage.HasAuthoredMetadata(key):stage.SetMetadata(key,source_stage.GetMetadata(key))
if source_stage.GetDefaultPrim():stage.SetDefaultPrim(stage.GetPrimAtPath(source_stage.GetDefaultPrim().GetPath()))
over=stage.OverridePrim(prim_path);xf=UsdGeom.Xformable(over);op=xf.AddTransformOp(opSuffix='freshReset');op.Set(local);xf.SetXformOpOrder([op],reset);stage.GetRootLayer().Save()
assert UsdGeom.GetStageMetersPerUnit(stage)==UsdGeom.GetStageMetersPerUnit(source_stage)==1
assert UsdGeom.GetStageUpAxis(stage)==UsdGeom.GetStageUpAxis(source_stage)=='Z'
metadata={k:stage.GetMetadata(k) for k in ['metersPerUnit','upAxis','timeCodesPerSecond','framesPerSecond']};del stage
target=scene/'scene.usd';target.unlink();target.write_bytes(layer_path.read_bytes())
def digest(x):return hashlib.sha256(x.read_bytes()).hexdigest()
def write(x,d):q=x.with_name(x.name+'.new');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(x)
ex=json.loads((scene/'pi05_execution.json').read_text());ex['simulator_files_sha256']['scene.usd']=digest(target);write(scene/'pi05_execution.json',ex);be=json.loads((scene/'pi05_backend.json').read_text());be['execution_config_sha256']=digest(scene/'pi05_execution.json');write(scene/'pi05_backend.json',be)
write(folder/'usd_override.json',{'source_usd':str((source/'scene.usd').resolve()),'override':'earphone root transform only; all physics/material/cameras/scoring inherited unchanged','stage_metadata_verified':metadata,'source_world_matrix':str(world),'randomized_world_matrix':str(desired)})
