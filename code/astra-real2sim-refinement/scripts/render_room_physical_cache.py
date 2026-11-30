"""Render-only viewer of saved native dynamics; never used to generate replay evidence."""
import argparse
import json
import os
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser();p.add_argument('bundle',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
os.environ['OMNI_KIT_ACCEPT_EULA']='Y'
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'active_gpu':0,'physics_gpu':0,'multi_gpu':False,'renderer':'RayTracedLighting','anti_aliasing':0})
try:
    import cv2
    import omni.usd
    import omni.replicator.core as rep
    from pxr import Usd,UsdGeom,Gf
    a.output.mkdir(parents=True,exist_ok=True)
    stage_path=a.bundle/'scene.usd'
    omni.usd.get_context().open_stage(str(stage_path))
    for _ in range(12):app.update()
    stage=omni.usd.get_context().get_stage();stage.SetEditTarget(stage.GetSessionLayer())
    cache=np.load(a.bundle/'physical_replay/physics_cache.npz',allow_pickle=False)
    product=rep.create.render_product('/Cameras/placement_review',(640,360))
    annotator=rep.AnnotatorRegistry.get_annotator('rgb');annotator.attach([product])
    samples=[]
    for index in [0,len(cache['time_s'])//2,len(cache['time_s'])-1]:
        for path,world in zip(cache['body_paths'],cache['body_transforms'][index]):
            prim=stage.GetPrimAtPath(str(path));parent=prim.GetParent()
            parent_world=np.array(UsdGeom.Xformable(parent).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
            local=np.linalg.inv(parent_world)@world
            xf=UsdGeom.Xformable(prim);xf.ClearXformOpOrder();xf.AddTransformOp(opSuffix='cacheView').Set(Gf.Matrix4d(local.T.tolist()))
        for _ in range(20):rep.orchestrator.step(rt_subframes=2,delta_time=0,pause_timeline=True)
        rgb=np.asarray(annotator.get_data())[:,:,:3]
        assert rgb.std()>2
        filename=f'room_{index:06d}.png';cv2.imwrite(str(a.output/filename),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        samples.append({'cache_index':index,'time_s':float(cache['time_s'][index]),'file':filename})
    (a.output/'cache_playback.json').write_text(json.dumps({'passed':True,'bundle':str(a.bundle),'render_only_saved_dynamics':True,'samples':samples},indent=2)+'\n')
finally:app.close()
