"""Render physics states with the source Blender assets; never run their baked animation."""
import argparse, json, sys, math
from pathlib import Path
import bpy
sys.path.insert(0,str(Path(__file__).resolve().parent))
from blender_refinement_assets import procedural_object,lighting,appearance_material
import numpy as np
from mathutils import Matrix,Quaternion,Vector

def linear(value):
    return value/12.92 if value<=.04045 else ((value+.055)/1.055)**2.4

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--scene-spec",required=True,type=Path)
    p.add_argument("--episode-dir",required=True,type=Path)
    p.add_argument("--frames",default="all")
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--save-scene",type=Path)
    p.add_argument("--samples",type=int,default=4)
    p.add_argument("--device",choices=["CPU","CUDA"],default="CPU")
    args=p.parse_args(sys.argv[sys.argv.index("--")+1:])
    spec=json.loads(args.scene_spec.read_text());seed=Path(spec["seed_dir"])
    source=seed/"arx_x5_physical_replay.blend"
    bpy.ops.wm.open_mainfile(filepath=str(source),load_ui=False,use_scripts=False)
    scene=bpy.context.scene
    bpy.context.preferences.filepaths.save_version=0
    if scene.rigidbody_world:scene.rigidbody_world.enabled=False
    scene.frame_set(1);bpy.context.view_layer.update()
    scene["real2sim_revision_file"]=str(args.scene_spec.resolve())
    scene["real2sim_physics_solver"]="MuJoCo; this Blender scene renders solver states"
    manifest=json.loads((seed/"blender_manifest.json").read_text())
    poses=np.load(args.episode_dir/"rollout.npz")
    bids={str(name):i for i,name in enumerate(poses["link_ids"])}
    bindings=[]
    for link in spec["links"]:
        source_body=Matrix.Identity(4) if "procedural" in link else Matrix(manifest["bodies"][link["id"]]["world_from_body"])
        for part in link["texture"]["parts"]:
            if "procedural" in link:
                definition=next(p for p in link["procedural"]["parts"] if p["name"]==part["geom"])
                ob,procedural_local=procedural_object(definition,part)
            else:ob=bpy.data.objects.get(part["blender_object"])
            if ob is None:raise ValueError("Missing visual binding: "+str(part["blender_object"]))
            local=procedural_local if "procedural" in link else source_body.inverted()@ob.matrix_world.copy()
            override=link["geo"]["mesh_overrides"].get(part["mesh"])
            if override:
                before=set(bpy.data.objects)
                bpy.ops.wm.stl_import(filepath=override["path"])
                added=[o for o in bpy.data.objects if o not in before]
                if len(added)!=1:raise ValueError("Expected a single replacement mesh")
                mesh=added[0].data.copy();bpy.data.objects.remove(added[0],do_unlink=True)
                materials=list(ob.data.materials);ob.data=mesh
                for material in materials:ob.data.materials.append(material)
                local=Matrix.Identity(4)
            ob["real2sim_link_id"]=link["id"]
            ob["real2sim_physics_json"]=json.dumps(link["physics"])
            bindings.append((ob,bids[link["id"]],local,link["geo"]["scale"]))
            ob.data=ob.data.copy()
            # The canonical scene currently exposes scalar RGBA/roughness/metallic.
            # Rebuild the shader so inherited node graphs cannot ignore those values.
            ob.data.materials.clear()
            ob.data.materials.append(appearance_material(ob.name,part))
            for surface in (ob.data.polygons if ob.type=="MESH" else ob.data.splines):surface.material_index=0
            ob.pass_index=bids[link["id"]]+1
    for ob in scene.objects:
        if ob.animation_data:ob.animation_data_clear()
        for constraint in list(ob.constraints):ob.constraints.remove(constraint)
    for ob,_,_,_ in bindings:ob.parent=None
    camera_names=[str(x) for x in poses["camera_names"]]
    for name in camera_names:
        if name not in bpy.data.objects:raise ValueError("Missing camera: "+name)
        camera=bpy.data.objects[name];camera.parent=None
        index=camera_names.index(name)
        fovy=float(poses['camera_fovy'][index]) if 'camera_fovy' in poses else spec.get('cameras',{}).get(name,{}).get('fovy')
        if fovy is not None:
            camera.data=camera.data.copy();camera.data.sensor_fit='VERTICAL';camera.data.sensor_height=24.
            camera.data.lens=24./(2*math.tan(math.radians(fovy)/2))
    lights=lighting(scene,spec,camera_names)
    scene.render.use_persistent_data=True
    scene.render.engine="CYCLES";scene.cycles.samples=args.samples;scene.cycles.use_denoising=False;scene.cycles.transparent_max_bounces=32
    scene.render.threads_mode="FIXED";scene.render.threads=8
    if args.device=="CUDA":
        prefs=bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type="CUDA";prefs.get_devices()
        available=[d for d in prefs.devices if d.type=="CUDA"]
        if not available:raise RuntimeError("No CUDA device")
        for d in prefs.devices:d.use=(d==available[0])
        scene.cycles.device="GPU"
    scene.render.resolution_x=320;scene.render.resolution_y=240;scene.render.resolution_percentage=100
    scene.render.image_settings.file_format="PNG";scene.render.image_settings.color_mode="RGB"
    scene.render.film_transparent=False
    scene.view_settings.view_transform="Standard"
    scene.view_settings.look="None";scene.view_settings.exposure=0;scene.view_settings.gamma=1
    scene.render.use_compositing=False
    selected=list(range(len(poses["time"]))) if args.frames=="all" else [int(x) for x in args.frames.split(",")]
    args.output.mkdir(parents=True,exist_ok=True)
    if any(i<0 or i>=len(poses["time"]) for i in selected):raise ValueError("Frame index outside rollout")
    for i in selected:
        for ob,bid,local,scale in bindings:
            world=Matrix.Translation(Vector(poses["position"][i,bid]))@Quaternion(poses["quaternion"][i,bid]).to_matrix().to_4x4()
            ob.matrix_world=world@Matrix.Diagonal(Vector([*scale,1]))@local
            if "link_present" in poses:ob.hide_render=not bool(poses["link_present"][bid])
        for c,name in enumerate(camera_names):
            cam=bpy.data.objects[name]
            world=Matrix(poses["camera_rotation"][i,c].tolist()).to_4x4()
            world.translation=Vector(poses["camera_position"][i,c])
            cam.matrix_world=world;scene.camera=cam
            if lights:lights["head"].matrix_world=world
            dest=args.output/name;dest.mkdir(exist_ok=True)
            scene.render.filepath=str(dest/f"{i:06d}.png")
            bpy.context.view_layer.update();bpy.ops.render.render(write_still=True)
        if args.save_scene and i==selected[0]:
            bpy.ops.wm.save_as_mainfile(filepath=str(args.save_scene.resolve()))
        print("RENDERED_PHYSICS_FRAME",i,flush=True)
    info={"source_blend":str(source),"scene_revision_file":str(args.scene_spec),"rollout":str(args.episode_dir/"rollout.npz"),
          "frames":selected,"timestamps":[float(poses["time"][i]) for i in selected],
          "pose_source":"MuJoCo rollout for every link and camera","source_animation_disabled":True,
          "renderer":"Blender Cycles","samples":args.samples,"device":args.device,
          "material_mapping":"Scalar RGBA opacity and roughness/metallic; no refractive glass or texture-map reconstruction",
          "lighting_mapping":scene.get("lighting_mapping_note","source Blender lighting retained"),
          "note":"RGB bridge; evaluation masks are provided by the separate segmentation path."}
    (args.output/"render_manifest.json").write_text(json.dumps(info,indent=2)+"\n")
if __name__=="__main__":main()
