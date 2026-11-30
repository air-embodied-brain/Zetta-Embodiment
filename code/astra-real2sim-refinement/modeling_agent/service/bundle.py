"""Portable bundle inventory, immutable robot contracts and complete episode exports."""
from __future__ import annotations
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET
import zipfile

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)

def asset_paths(bundle):
    bundle = Path(bundle).resolve()
    xml = bundle / "scene/scene.xml"
    root = ET.parse(xml).getroot()
    compiler = root.find("compiler")
    result = {}
    for tag, attr in [("mesh", "meshdir"), ("texture", "texturedir")]:
        directory = compiler.get(attr, "") if compiler is not None else ""
        for node in root.findall("asset/" + tag):
            if not node.get("file"):
                continue
            path = (xml.parent / directory / node.get("file")).resolve()
            # Seed bundles may share files with another version inside the project.
            result[(tag, node.get("name"))] = path
    return result

def robot_contract(bundle, prefixes=("left_", "right_"), *, cameras=True):
    bundle = Path(bundle)
    root = ET.parse(bundle / "scene/scene.xml").getroot()
    config = read(bundle / "runtime_config.json")
    records = []; assets = {"mesh": set(), "material": set(), "texture": set()}
    for body in root.findall(".//body"):
        if body.get("name", "").startswith(tuple(prefixes)):
            records.append(["body", dict(body.attrib)])
            for node in body:
                if node.tag == "body":
                    continue
                records.append(ET.tostring(node, encoding="unicode"))
                for tag in assets:
                    if node.get(tag):
                        assets[tag].add(node.get(tag))
    for material in root.findall("asset/material"):
        if material.get("name") in assets["material"] and material.get("texture"):
            assets["texture"].add(material.get("texture"))
    paths = asset_paths(bundle)
    for tag, names in assets.items():
        for node in root.findall("asset/" + tag):
            if node.get("name") in names:
                records.append(ET.tostring(node, encoding="unicode"))
                path = paths.get((tag, node.get("name")))
                if path is not None:
                    records.append([tag, node.get("name"), sha(path)])
    for tag in ("default", "option", "actuator", "equality", "contact"):
        node = root.find(tag)
        if node is not None:
            records.append(ET.tostring(node, encoding="unicode"))
    records.append({k: config[k] for k in
                    ("controller", "control_hz", "command_hz", "physics_hz", "action", "success_proxy")})
    controller = bundle / "bench_env.py"
    if controller.exists():
        records.append(["controller_sha256", sha(controller)])
    if cameras:
        records += [ET.tostring(n, encoding="unicode") for n in root.findall(".//camera")]
    return digest(records)

def inventory(bundle, prefixes=("left_", "right_")):
    bundle = Path(bundle)
    root = ET.parse(bundle / "scene/scene.xml").getroot()
    meshes = {x.get("name"): dict(x.attrib) for x in root.findall("asset/mesh")}
    materials = {x.get("name"): dict(x.attrib) for x in root.findall("asset/material")}
    parents = {child: parent for parent in root.iter() for child in parent}
    links = []
    for body in root.findall(".//body"):
        parent = parents[body]
        geoms = []
        textures = []
        for geom in body.findall("geom"):
            descriptor = dict(geom.attrib)
            if geom.get("mesh"):
                descriptor["mesh_asset"] = meshes[geom.get("mesh")]
            descriptor["role"] = "visual" if geom.get("contype") == "0" and geom.get("conaffinity") == "0" else "collision_or_shared"
            geoms.append(descriptor)
            if geom.get("material"):
                textures.append({"geom": geom.get("name"), **materials[geom.get("material")]})
        inertial = body.find("inertial")
        links.append({"id": body.get("name"), "parent": parent.get("name") if parent.tag == "body" else None,
                      "geometry": geoms, "texture": textures,
                      "physics": {"body": dict(body.attrib),
                                  "inertial": dict(inertial.attrib) if inertial is not None else None,
                                  "joints": [dict(x.attrib) for x in body if x.tag in {"joint", "freejoint"}]},
                      "locked": body.get("name", "").startswith(tuple(prefixes))})
    return {"schema_version": 1, "links": links,
            "lights": [dict(n.attrib) for n in root.findall(".//light")],
            "cameras": [dict(n.attrib) for n in root.findall(".//camera")],
            "textures": [dict(n.attrib) for n in root.findall("asset/texture")],
            "render": ET.tostring(root.find("visual"), encoding="unicode") if root.find("visual") is not None else None,
            "runtime": read(bundle / "runtime_config.json")}

def snapshot(source, destination, *, controller_source=None):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    for folder in ("scene", "episodes", "reference", "provenance"):
        if (source / folder).exists():
            shutil.copytree(source / folder, destination / folder, symlinks=False)
    for name in ("runtime_config.json", "bench_env.py", "policies.py", "evaluate.py",
                 "load_scene.py", "requirements.txt", "verify.py", "verify_scene_bundle.py"):
        origin = source / name
        if not origin.exists() and controller_source is not None:
            origin = Path(controller_source) / name
        if origin.exists():
            shutil.copy2(origin, destination / name)
    return destination

def export_episodes(source, destination, episode_ids, *, controller_source=None, videos=None):
    import mujoco
    import numpy as np
    source, destination = Path(source), Path(destination)
    snapshot(source, destination, controller_source=controller_source)
    cfg = read(destination / "runtime_config.json")
    if not set(episode_ids) <= set(cfg["episode_ids"]):
        raise ValueError("Export contains unknown episode")
    cfg["episode_ids"] = list(episode_ids)
    for key in ("reference_frame_counts", "source_reference_frame_counts"):
        cfg[key] = {str(e): cfg[key][str(e)] for e in episode_ids}
    write(destination / "runtime_config.json", cfg)
    for folder in ("episodes", "reference"):
        for path in (destination / folder).glob("episode_*"):
            number = int(path.stem.split("_")[1])
            if number not in episode_ids:
                path.unlink()
    spec = importlib.util.spec_from_file_location("astra_export_controller", destination / "bench_env.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    env = mod.PickUpTestTubeEnv(root=destination, image_observations=False)
    xml = ET.parse(destination / "scene/scene.xml").getroot()
    def numbers(x):
        return " ".join(format(float(v), ".17g") for v in x)
    entries = []
    try:
        for eid in episode_ids:
            env.reset(options={"episode_id": eid})
            tree = copy.deepcopy(xml)
            compiler = tree.find("compiler")
            compiler.set("meshdir", "../scene/assets")
            compiler.set("texturedir", "../scene/assets")
            for body in tree.findall(".//body"):
                bid = env.model.body(body.get("name")).id
                if env.model.body_parentid[bid] == 0 and env.model.body_jntnum[bid] == 0:
                    body.set("pos", numbers(env.model.body_pos[bid]))
                    body.set("quat", numbers(env.model.body_quat[bid]))
            with np.load(destination / f"episodes/episode_{eid:06d}.npz") as initial:
                for k, bid in enumerate(env.bids):
                    if initial["link_present"][k]:
                        continue
                    body = next(b for b in tree.findall(".//body") if b.get("name") == env.model.body(bid).name)
                    body.set("gravcomp", "1")
                    for geom in body.findall("geom"):
                        gid = env.model.geom(geom.get("name")).id
                        geom.set("rgba", numbers(env.model.geom_rgba[gid]))
                        geom.set("contype", "0"); geom.set("conaffinity", "0")
            for key in list(tree.findall("keyframe")):
                tree.remove(key)
            key = ET.SubElement(tree, "keyframe")
            ET.SubElement(key, "key", name="episode_initial_state", time="0",
                          qpos=numbers(env.data.qpos), qvel=numbers(env.data.qvel), ctrl=numbers(env.data.ctrl))
            path = destination / f"episodes/episode_{eid:06d}.xml"
            ET.indent(tree); ET.ElementTree(tree).write(path, encoding="unicode")
            compiled = mujoco.MjModel.from_xml_path(str(path))
            data = mujoco.MjData(compiled)
            mujoco.mj_resetDataKeyframe(compiled, data, 0)
            mujoco.mj_forward(compiled, data)
            np.testing.assert_allclose(data.qpos, env.data.qpos, atol=1e-12, rtol=0)
            np.testing.assert_allclose(data.xpos, env.data.xpos, atol=1e-10, rtol=0)
            entries.append({"episode_id": eid, "mjcf": path.name})
            write(path.with_suffix(".json"), {
                "episode_id": eid, "links": [
                    {"id": name, "position_world_m": env.data.xpos[bid].tolist(),
                     "quaternion_world_wxyz": env.data.xquat[bid].tolist()}
                    for name, bid in zip(env.link_names, env.bids)],
                "cameras": env.camera_calibration()})
    finally:
        env.close()
    write(destination / "episodes/index.json", {"episode_ids": list(episode_ids), "episodes": entries})
    refresh_metadata(destination)
    if videos is not None:
        (destination / "videos").mkdir(exist_ok=True)
        for eid in episode_ids:
            path = Path(videos) / f"episode_{eid:06d}/real_mujoco.mp4"
            if not path.exists():
                raise FileNotFoundError(path)
            shutil.copy2(path, destination / f"videos/episode_{eid:06d}.mp4")
    (destination / "readme.md").write_text(Path(__file__).with_name("scene_readme.md").read_text())
    manifest = {str(p.relative_to(destination)): sha(p)
                for p in sorted(destination.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}
    write(destination / "manifest.json", {"files": manifest, "episode_ids": list(episode_ids)})
    archive = destination.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name in [*manifest, "manifest.json"]:
            z.write(destination / name, str(Path(destination.name) / name))
    with zipfile.ZipFile(archive) as z:
        if z.testzip():
            raise ValueError("Corrupt scene archive")
    archive.with_suffix(".zip.sha256").write_text(sha(archive) + "  " + archive.name + "\n")
    return archive


def refresh_metadata(bundle):
    """Derive every descriptive sidecar from the exported, compiled MJCF."""
    import mujoco
    bundle = Path(bundle)
    root = ET.parse(bundle / "scene/scene.xml").getroot()
    model = mujoco.MjModel.from_xml_path(str(bundle / "scene/scene.xml"))
    cfg = read(bundle / "runtime_config.json")
    write(bundle / "scene/parameters.json", inventory(bundle))
    bodies = [{
        "name": model.body(i).name, "mass_kg": float(model.body_mass[i]),
        "inertia_kg_m2": model.body_inertia[i].tolist(),
        "inertial_position_m": model.body_ipos[i].tolist(),
        "inertial_quaternion_wxyz": model.body_iquat[i].tolist(),
        "gravity_compensation": float(model.body_gravcomp[i]),
    } for i in range(model.nbody)]
    geoms = [{
        "name": model.geom(i).name, "body": model.body(model.geom_bodyid[i]).name,
        "type": int(model.geom_type[i]), "size": model.geom_size[i].tolist(),
        "friction": model.geom_friction[i].tolist(), "contype": int(model.geom_contype[i]),
        "conaffinity": int(model.geom_conaffinity[i]), "condim": int(model.geom_condim[i]),
        "solref": model.geom_solref[i].tolist(), "solimp": model.geom_solimp[i].tolist(),
    } for i in range(model.ngeom)]
    write(bundle / "scene/physics.json", {
        "authoritative_model": "scene.xml", "scene_sha256": sha(bundle / "scene/scene.xml"),
        "solver_options": dict(root.find("option").attrib), "bodies": bodies, "geoms": geoms,
        "active_robot_mass_kg_excluding_fixed_base": sum(
            b["mass_kg"] for b in bodies if b["name"].startswith("right_") and b["name"] != "right_base_link")})
    write(bundle / "scene/materials.json", {
        "materials": [dict(x.attrib) for x in root.findall("asset/material")],
        "textures": [dict(x.attrib) for x in root.findall("asset/texture")]})
    visual = root.find("visual")
    write(bundle / "scene/lighting.json", {
        "visual": {x.tag: dict(x.attrib) for x in visual} if visual is not None else {},
        "lights": [dict(x.attrib) for x in root.findall(".//light")]})
    write(bundle / "scene/cameras.json", {
        "width": cfg.get("image_width", 320), "height": cfg.get("image_height", 240),
        "policy_fps": cfg["control_hz"], "video_fps": cfg.get("video_fps", 30),
        "cameras": [dict(x.attrib) for x in root.findall(".//camera")],
        "note": "Mounts immutable; per-episode initial world extrinsics are in episodes/*.json."})
    parents = {child: parent for parent in root.iter() for child in parent}
    links = root.findall(".//body")
    write(bundle / "scene/collections.json", {
        "groups": {"robot": [b.get("name") for b in links if b.get("name", "").startswith(("left_", "right_"))],
                   "environment": [b.get("name") for b in links if not b.get("name", "").startswith(("left_", "right_"))]},
        "hierarchy": [{"body": b.get("name"), "parent": parents[b].get("name", "world")} for b in links]})

def rebuild_archive(bundle):
    """Refresh metadata and checksums without changing accepted geometry or actions."""
    bundle = Path(bundle)
    refresh_metadata(bundle)
    files = {str(p.relative_to(bundle)): sha(p) for p in sorted(bundle.rglob("*"))
             if p.is_file() and p.name != "manifest.json" and "__pycache__" not in p.parts}
    write(bundle / "manifest.json", {"files": files, "episode_ids": read(bundle / "runtime_config.json")["episode_ids"]})
    archive = bundle.with_suffix(".zip")
    temporary = archive.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name in [*files, "manifest.json"]:
            z.write(bundle / name, str(Path(bundle.name) / name))
    with zipfile.ZipFile(temporary) as z:
        if z.testzip():
            raise ValueError("Corrupt scene archive")
    temporary.replace(archive)
    archive.with_suffix(".zip.sha256").write_text(sha(archive) + "  " + archive.name + "\n")
    return archive
