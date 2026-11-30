"""Build a diagnostic-only legacy overlay after checking visual-frame identity."""
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from pxr import Usd,UsdGeom,UsdPhysics,Sdf

AE=Path('/opt/zetta-rsr/code/Agentic-Embodied')
OUT=Path('/opt/zetta-rsr/code/rax/artifacts/gripper-execution-check-20261120')
canonical=Usd.Stage.Open(str(AE/'runs/pi05_aligned_laptop_room_test1/episode_000000/scene.usd'))
sealed=Usd.Stage.Open(str(AE/'runs/pi05_multitask_v10_replay7_step1800/pen/pen--episode043/episode_000000/scene.usd'))
cache=UsdGeom.XformCache()


def vertices(stage,path):
    body=stage.GetPrimAtPath(path)
    inverse=np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(body)).T)
    values=[]
    for prim in Usd.PrimRange(body):
        if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputeVisibility()=='invisible':continue
        points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),dtype=float)
        transform=inverse @ np.asarray(cache.GetLocalToWorldTransform(prim)).T
        values.append((np.c_[points,np.ones(len(points))] @ transform.T)[:,:3])
    if not values:raise RuntimeError('Missing visible finger mesh '+path)
    return np.concatenate(values)


def main():
    rows=[]
    fingers=('left_link7','left_link8','right_link17','right_link18')
    for name in fingers:
        path='/PlacedRobot/Bodies/'+name
        a=vertices(canonical,path);b=vertices(sealed,path)
        error=max(float(cKDTree(a).query(b)[0].max()),float(cKDTree(b).query(a)[0].max()))
        row={'body':path,'canonical_vertices':len(a),'sealed_vertices':len(b),'body_local_vertex_error_m':error}
        rows.append(row)
        print(row,flush=True)
        if error>1e-6:raise RuntimeError('Finger body-local visual geometry differs; do not transfer colliders')
    output=OUT/'qualified-fingers-test.usda'
    if output.exists():raise FileExistsError(output)
    stage=Usd.Stage.CreateNew(str(output));layer=stage.GetRootLayer()
    layer.subLayerPaths.append(str(AE/'export/assets/robot_collision_baked.usdc'))
    source=canonical.Flatten()
    for name in fingers:
        body='/PlacedRobot/Bodies/'+name
        for prim in Usd.PrimRange(sealed.GetPrimAtPath(body)):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI.Apply(stage.OverridePrim(prim.GetPath())).CreateCollisionEnabledAttr(False)
        path=body+'/collision_fix_v1'
        if not canonical.GetPrimAtPath(path):raise RuntimeError('Qualified finger collider group missing')
        Sdf.CreatePrimInLayer(layer,Sdf.Path(path).GetParentPath())
        Sdf.CopySpec(source,path,layer,path)
    layer.Save()
    earlier=Path('/opt/zetta-rsr/code/rax/artifacts/wipe-whiteboard-four-new-20261117/export/robot_collision.py')
    current=AE/'export/robot_collision.py'
    def monitor(path):
        text=path.read_text();node=next(n for n in ast.parse(text).body if isinstance(n,ast.ClassDef) and n.name=='ContactMonitor')
        return ast.get_source_segment(text,node)
    summary={'visual_compatibility':rows,'test_overlay':str(output),
             'contact_monitor_unchanged_from_earlier_session':monitor(earlier)==monitor(current),
             'whole_overlay_sha256':hashlib.sha256((AE/'export/assets/robot_collision_baked.usdc').read_bytes()).hexdigest()}
    (OUT/'qualified-finger-overlay-check.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
