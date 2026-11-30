"""Shared link contracts and deterministic MJCF compilation."""
from pathlib import Path
import copy, hashlib, json, math, xml.etree.ElementTree as ET
import numpy as np
from ..storage import atomic_json
from .data import sha_file
from .camera import validate_cameras,patch_camera,compile_cameras
from .collision_proxy import validate_proxy,replace_collisions
from .primitive_mesh import convert_scaled_primitive
from .procedural import validate_procedural,append_bodies
from .lighting import validate_lighting,patch_lighting,compile_lighting

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def numbers(x):return " ".join(f"{float(v):.12g}" for v in np.asarray(x).ravel())
def vec(node,key,default):return np.fromstring(node.get(key,default),sep=" ")

def seed_scene(seed):
    seed=Path(seed).resolve()
    root=ET.parse(seed/"scene.xml").getroot()
    manifest=json.loads((seed/"blender_manifest.json").read_text())
    ref=np.load(seed/"blender_reference.npz")
    links=[]; parents={}
    for parent in root.iter():
        for child in parent:parents[child]=parent
    materials={m.get("name"):m for m in root.findall("asset/material")}
    objects={o["name"]:o for o in manifest["objects"]}
    for body in root.iter("body"):
        parent=parents[body];inertial=body.find("inertial")
        visuals=[];collisions=[]
        for geom in body.findall("geom"):
            if geom.get("group")=="2":
                mat=materials.get(geom.get("material"))
                obj=objects.get(geom.get("name","").removeprefix("v_"),{})
                visuals.append({"geom":geom.get("name"),"mesh":geom.get("mesh"),
                                "blender_object":obj.get("source"),"rgba":vec(mat,"rgba","1 1 1 1").tolist() if mat is not None else [1]*4,
                                "roughness":obj.get("roughness",.5),"metallic":obj.get("metallic",0.)})
            else:collisions.append(geom.get("name"))
        link={"id":body.get("name"),"parent":parent.get("name") if parent.tag=="body" else None,
              "geo":{"scale":[1.,1.,1.],"mesh_overrides":{},"collision_overrides":{}},
              "texture":{"parts":visuals},
              "physics":{"mass_kg":float(inertial.get("mass")) if inertial is not None else None,
                         "friction":None,"solref":None},
              "rest_pose":{"position":vec(body,"pos","0 0 0").tolist(),"quaternion_wxyz":vec(body,"quat","1 0 0 0").tolist()},
              "dynamic":body.find("freejoint") is not None,"collision_geoms":collisions}
        links.append(link)
    assets={str(p.relative_to(seed)):sha_file(p) for p in seed.rglob("*") if p.is_file() and p.suffix in {".stl",".xml",".urdf",".npz",".blend",".json"} and p.name!="checksums.json"}
    return {"schema_version":1,"task":"PickUpTestTube","world_frame":"seed_blender_world_meters_z_up",
            "seed_dir":str(seed),"seed_hashes":assets,"links":links,
            "controller":{"source_arm":"right","inactive_arm":"source_static_prior",
                          "inactive_q":ref["joint_targets"][0,8:].tolist(),
                          "gripper_encoder_open":-3.1738767623901367,"gripper_encoder_closed":-.8346681594848633,
                          "finger_open_m":.044,"finger_closed_m":.030,"force_scale":1.},
            "solver":{"timestep":1/960,"iterations":100},
            "calibration_status":"inherited_estimate_not_measured"}

def validate_scene(scene):
    if scene.get("schema_version")!=1:raise ValueError("Unsupported scene schema")
    digest(scene)
    ids=[x["id"] for x in scene["links"]]
    if len(ids)!=len(set(ids)) or not ids:raise ValueError("Duplicate/empty links")
    links={x["id"]:x for x in scene["links"]}
    for link in links.values():
        validate_proxy(link)
        if link["parent"] is not None and link["parent"] not in links:raise ValueError("Unknown parent")
        seen=set();current=link
        while current is not None:
            if current["id"] in seen:raise ValueError("Link graph cycle")
            seen.add(current["id"]);current=links.get(current["parent"])
        s=np.asarray(link["geo"]["scale"],float)
        if s.shape!=(3,) or not np.isfinite(s).all() or np.any(s<=0) or np.any(s>10):raise ValueError("Invalid geometry scale")
        mass=link["physics"]["mass_kg"]
        if mass is not None and (not math.isfinite(mass) or mass<=0):raise ValueError("Invalid mass")
        for key,n in [("friction",3),("solref",2)]:
            value=link["physics"][key]
            if value is not None and (len(value)!=n or not np.isfinite(value).all() or np.any(np.array(value)<=0)):
                raise ValueError("Invalid contact parameters")
        for part in link["texture"]["parts"]:
            rgba=np.asarray(part["rgba"])
            if rgba.shape!=(4,) or not np.isfinite(rgba).all() or np.any(rgba<0) or np.any(rgba>1):raise ValueError("Invalid RGBA")
            if not 0<=part["roughness"]<=1:raise ValueError("Invalid roughness")
    validate_procedural(scene)
    validate_cameras(scene)
    validate_lighting(scene)
    c=scene["controller"]
    if c["gripper_encoder_closed"]<=c["gripper_encoder_open"] or not 0<=c["finger_closed_m"]<=c["finger_open_m"]<=.044:raise ValueError("Invalid gripper mapping")
    if not 0<c["force_scale"]<=10:raise ValueError("Invalid force scale")
    dt=scene["solver"]["timestep"]
    if not 1e-5<=dt<=1/120 or not 1<=scene["solver"]["iterations"]<=1000:raise ValueError("Invalid solver")
    return scene

def compile_scene(scene,output,verify_assets=True):
    validate_scene(scene)
    seed=Path(scene["seed_dir"]);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if verify_assets:
        for name,expected in scene["seed_hashes"].items():
            if sha_file(seed/name)!=expected:raise ValueError("Seed asset changed: "+name)
    root=ET.parse(seed/"scene.xml").getroot()
    root.find("compiler").set("meshdir",str(seed/"meshes"))
    root.find("option").set("timestep",str(scene["solver"]["timestep"]))
    root.find("option").set("iterations",str(scene["solver"]["iterations"]))
    append_bodies(scene,root)
    meshes={x.get("name"):x for x in root.findall("asset/mesh")}
    materials={x.get("name"):x for x in root.findall("asset/material")}
    bodies={x.get("name"):x for x in root.iter("body")}
    for link in scene["links"]:
        body=bodies[link["id"]];scale=np.array(link["geo"]["scale"])
        replace_collisions(link,body)
        touched=set()
        for g in body.findall("geom"):
            g.set("pos",numbers(vec(g,"pos","0 0 0")*scale))
            mesh_name=g.get("mesh")
            if mesh_name and mesh_name not in touched:
                mesh=meshes[mesh_name]
                mesh.set("scale",numbers(vec(mesh,"scale","1 1 1")*scale));touched.add(mesh_name)
            elif g.get("size"):
                size=vec(g,"size","")
                rotated=not np.allclose(vec(g,"quat","1 0 0 0"),[1,0,0,0])
                if not np.allclose(scale,scale[0]) and (g.get("type")!="box" or rotated):
                    generated=convert_scaled_primitive(root,g,scale)
                    meshes[generated]=root.find("asset/mesh[@name='"+generated+"']");touched.add(generated)
                else:
                    size=size*scale if g.get("type")=="box" else size*scale[0]
                    g.set("size",numbers(size))
            if g.get("group")!="2":
                for key in ("friction","solref"):
                    if link["physics"][key] is not None:g.set(key,numbers(link["physics"][key]))
        for key in ("mesh_overrides","collision_overrides"):
            for mesh_name,override in link["geo"][key].items():
                if mesh_name not in touched:raise ValueError("Override must target an owned mesh")
                path=Path(override["path"]).resolve()
                if sha_file(path)!=override["sha256"]:raise ValueError("Mesh override hash mismatch")
                mesh=meshes[mesh_name]
                for attr in ["vertex","face","normal","texcoord"]:mesh.attrib.pop(attr,None)
                mesh.set("file",str(path))
        for part in link["texture"]["parts"]:
            geom=body.find("geom[@name='"+part["geom"]+"']")
            if geom is None or geom.get("group")!="2":raise ValueError("Unknown visual part")
            mat=materials[geom.get("material")]
            mat.set("rgba",numbers(part["rgba"]));mat.set("shininess",str(max(.01,1-part["roughness"])))
            mat.set("specular",str(.25+.4*part["metallic"]))
        inertial=body.find("inertial")
        if inertial is not None:
            old=float(inertial.get("mass"));new=link["physics"]["mass_kg"];ratio=new/old
            inertial.set("mass",str(new));inertial.set("pos",numbers(vec(inertial,"pos","0 0 0")*scale))
            if inertial.get("fullinertia"):
                v=vec(inertial,"fullinertia","")
                inertia=np.array([[v[0],v[3],v[4]],[v[3],v[1],v[5]],[v[4],v[5],v[2]]])
                covariance=np.trace(inertia)/2*np.eye(3)-inertia
                covariance=np.diag(scale)@covariance@np.diag(scale)*ratio
                inertia=np.trace(covariance)*np.eye(3)-covariance
                if np.linalg.eigvalsh(inertia).min()<=0:raise ValueError("Non-positive inertia")
                inertial.set("fullinertia",numbers([inertia[0,0],inertia[1,1],inertia[2,2],inertia[0,1],inertia[0,2],inertia[1,2]]))
            elif not np.allclose(scale,1):raise ValueError("Geometry change requires full inertia tensor")
            elif inertial.get("diaginertia"):inertial.set("diaginertia",numbers(vec(inertial,"diaginertia","")*ratio))
    for motor in root.find("actuator"):
        if "joint7" in motor.get("name","") or "joint8" in motor.get("name",""):
            motor.set("forcerange",numbers(vec(motor,"forcerange","-4 4")*scene["controller"]["force_scale"]))
    compile_cameras(scene,root)
    compile_lighting(scene,root)
    path=output/"scene.xml";ET.indent(root);ET.ElementTree(root).write(path,encoding="unicode")
    atomic_json(output/"scene.json",scene)
    return path

def apply_patch(scene,patch):
    if patch["base_revision"]!=digest(scene):raise ValueError("Stale base revision")
    result=copy.deepcopy(scene);lookup={x["id"]:x for x in result["links"]}
    if not patch.get("rationale") or not patch.get("operations"):raise ValueError("Patch needs rationale and operations")
    for op in patch["operations"]:
        if op["target"]=="initialization_model":
            result.setdefault("initialization_model",{}).update(copy.deepcopy(op["changes"]));continue
        if op["target"]=="solver":
            if set(op["changes"])-set(result["solver"]):raise ValueError("Unknown solver field")
            result["solver"].update(copy.deepcopy(op["changes"]));continue
        if op["target"]=="add_link":
            link=copy.deepcopy(op["link"])
            if link["id"] in lookup or "procedural" not in link:raise ValueError("New link must have a unique procedural definition")
            result["links"].append(link);lookup[link["id"]]=link;continue
        if op["target"]=="episode_initialization":
            existing=result.setdefault("episode_initialization",{})
            for eid,entry in op["changes"].items():
                if eid not in existing:existing[eid]=copy.deepcopy(entry);continue
                for name,pose in entry["poses"].items():
                    if name in existing[eid]["poses"] and existing[eid]["poses"][name]!=pose:raise ValueError("Previously introduced per-link reset poses are frozen; use a shared correction model")
                if entry.get("source_frames")!=[0] or not entry.get("evidence"):raise ValueError("First-frame evidence required")
                existing[eid]["poses"].update(copy.deepcopy(entry["poses"]))
                existing[eid].setdefault("additional_evidence",[]).append(entry["evidence"])
            continue
        if op["target"]=="lighting":
            patch_lighting(result,op["changes"]);continue
        if op["target"].startswith("camera:"):
            patch_camera(result,op["target"].split(":",1)[1],op["changes"])
            continue
        if op["target"]=="controller":
            target=result["controller"];allowed=set(target)-{"source_arm","inactive_arm","inactive_q"}
        else:
            if op["target"] not in lookup or op["section"] not in {"geo","texture","physics"}:raise ValueError("Invalid patch scope")
            target=lookup[op["target"]][op["section"]];allowed=set(target)
            if op["section"]=="geo":allowed.add("collision_primitives")
        if not set(op["changes"]).issubset(allowed):raise ValueError("Unknown patch parameters")
        target.update(copy.deepcopy(op["changes"]))
    return validate_scene(result)
