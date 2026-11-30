"""Static comparison of current and previously qualified finger colliders."""
import hashlib
import json
from pathlib import Path
from pxr import Usd,UsdGeom,UsdPhysics

AE=Path('/opt/zetta-rsr/code/Agentic-Embodied')
OUT=Path('/opt/zetta-rsr/code/rax/artifacts/gripper-execution-check-20261120')
SCENES={
    'canonical_laptop':AE/'runs/pi05_aligned_laptop_room_test1/episode_000000',
    'canonical_pen':AE/'runs/pi05_aligned_pen_room_test1/episode_000000',
    'sealed043':AE/'runs/pi05_multitask_v10_replay7_step1800/pen/pen--episode043/episode_000000',
}
report={}
for label,episode in SCENES.items():
    config=json.loads((episode/'isaacsim.json').read_text())
    stage=Usd.Stage.Open(str(episode/config['stage']))
    data={}
    for name in ('left_link7','left_link8','right_link17','right_link18'):
        body=stage.GetPrimAtPath('/PlacedRobot/Bodies/'+name)
        row={'enabled':[],'disabled':[],'visuals':[]}
        for prim in Usd.PrimRange(body):
            path=str(prim.GetPath())
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                enabled=UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
                mesh=UsdGeom.Mesh(prim)
                points=mesh.GetPointsAttr().Get() if mesh else []
                description={'path':path,'type':prim.GetTypeName(),'points':len(points or []),
                             'approximation':UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get(),
                             'layers':[p.layer.identifier for p in prim.GetPrimStack()]}
                row['enabled' if enabled else 'disabled'].append(description)
            elif prim.IsA(UsdGeom.Mesh):row['visuals'].append(path)
        data[name]=row
        print(label,name,'enabled',len(row['enabled']),'disabled',len(row['disabled']),
              'methods',sorted(set(str(r['approximation']) for r in row['enabled'])),flush=True)
        for r in row['enabled'][:3]:print(' ',r['path'],r['points'],r['approximation'],flush=True)
    report[label]=data
asset=AE/'export/assets/robot_collision_baked.usdc'
stage=Usd.Stage.Open(str(asset))
report['whole_robot_overlay']={'sha256':hashlib.sha256(asset.read_bytes()).hexdigest(),
    'finger_prims':[str(p.GetPath()) for p in stage.TraverseAll() if any('/'+name+'/' in str(p.GetPath()) for name in ('left_link7','left_link8','right_link17','right_link18'))]}
(OUT/'finger-collider-static-comparison.json').write_text(json.dumps(report,indent=2))
print('overlay finger specs',len(report['whole_robot_overlay']['finger_prims']))
