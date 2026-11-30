"""Author and render a USD initial-state visual reference from resolved MJCF data.
This stage is a visual validation artifact, not the dynamic rollout stage.
"""
import argparse,json,math
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('--bundle',type=Path,required=True); a=p.parse_args(); b=a.bundle.resolve()
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'renderer':'RaytracedLighting'})
import numpy as np
from pxr import Usd,UsdGeom,UsdLux,Gf
import omni.usd
from isaacsim.sensors.camera import Camera
from PIL import Image
try:
    omni.usd.get_context().new_stage(); stage=omni.usd.get_context().get_stage()
    UsdGeom.SetStageMetersPerUnit(stage,1); UsdGeom.SetStageUpAxis(stage,'Z')
    world=UsdGeom.Xform.Define(stage,'/World'); stage.SetDefaultPrim(world.GetPrim())
    light=UsdLux.DomeLight.Define(stage,'/World/Light'); light.CreateIntensityAttr(700)
    data=json.loads((b/'initial_geometry.json').read_text()); arrays=np.load(b/'initial_geometry.npz')
    def pose(obj,e):
        # USD uses row vectors; MuJoCo rotations use column vectors.
        matrix=Gf.Matrix4d(1)
        r=e['rotation']
        matrix.SetRotate(Gf.Matrix3d(*[r[j][i] for i in range(3) for j in range(3)]))
        matrix.SetTranslateOnly(Gf.Vec3d(*e['position']))
        UsdGeom.Xformable(obj).AddTransformOp().Set(matrix)
    for i,e in enumerate(data['geoms']):
        path=f'/World/geom_{i}'; typ=e['type']; size=e['size']
        if typ==7:
            obj=UsdGeom.Mesh.Define(stage,path); v=arrays[e['mesh']+'_vertices']; f=arrays[e['mesh']+'_faces']; obj.CreatePointsAttr(v.tolist()); obj.CreateFaceVertexCountsAttr([3]*len(f)); obj.CreateFaceVertexIndicesAttr(f.flatten().tolist()); obj.CreateSubdivisionSchemeAttr('none')
        elif typ==6:
            obj=UsdGeom.Cube.Define(stage,path); obj.CreateSizeAttr(2); UsdGeom.Xformable(obj).AddScaleOp().Set(Gf.Vec3f(*size))
        elif typ==2:
            obj=UsdGeom.Sphere.Define(stage,path); obj.CreateRadiusAttr(size[0])
        elif typ in (3,5):
            obj=(UsdGeom.Capsule if typ==3 else UsdGeom.Cylinder).Define(stage,path); obj.CreateRadiusAttr(size[0]); obj.CreateHeightAttr(2*size[1]); obj.CreateAxisAttr('Z')
        elif typ==0:
            obj=UsdGeom.Cube.Define(stage,path); obj.CreateSizeAttr(2); UsdGeom.Xformable(obj).AddScaleOp().Set(Gf.Vec3f(size[0] or 5,size[1] or 5,0.0001))
        else: raise RuntimeError(f'Unsupported visual geom type {typ}')
        pose(obj,e); obj.CreateDisplayColorAttr([Gf.Vec3f(*e['rgba'][:3])]); obj.GetPrim().SetCustomData({'source_geom':e['name']})
    cams=[]
    for e in data['cameras']:
        path='/World/'+e['name']; obj=UsdGeom.Camera.Define(stage,path); pose(obj,e)
        obj.CreateVerticalApertureAttr(24); obj.CreateHorizontalApertureAttr(32); obj.CreateFocalLengthAttr(12/math.tan(math.radians(e['fovy']/2))); obj.CreateClippingRangeAttr(Gf.Vec2f(.001,10))
        cams.append((e['name'],path))
    stage.GetRootLayer().Export(str(b/'initial_visual.usdc'))
    import omni.replicator.core as rep
    annotators=[]
    for name,path in cams:
        product=rep.create.render_product(path,(320,240))
        annotator=rep.AnnotatorRegistry.get_annotator('rgb'); annotator.attach([product])
        annotators.append((name,annotator))
    for _ in range(5): rep.orchestrator.step(rt_subframes=8)
    report={'geometry_count':len(data['geoms']),'cameras':{}}
    for name,annotator in annotators:
        rgba=annotator.get_data()
        if rgba is None or rgba.size==0: raise RuntimeError(f'Empty camera {name}')
        rgb=np.asarray(rgba[:,:,:3],dtype=np.uint8); Image.fromarray(rgb).save(b/(name+'.png')); report['cameras'][name]={'shape':list(rgb.shape),'mean':float(rgb.mean()),'std':float(rgb.std())}
    (b/'render_validation.json').write_text(json.dumps(report,indent=2))
except BaseException:
    import traceback
    (b/'render_error.txt').write_text(traceback.format_exc())
    raise
finally:
    app.close()
