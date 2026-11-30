"""Validate arbitrary nonrobot assets while preserving executable and robot contracts."""
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET
from .bundle import read, sha, digest, robot_contract, asset_paths, snapshot, write

def _canonical(node):
    return [node.tag, sorted(node.attrib.items()), (node.text or "").strip(),
            [_canonical(child) for child in node]]

def _structure(bundle, prefixes):
    root = ET.parse(Path(bundle)/"scene/scene.xml").getroot()
    parents = {child: parent for parent in root.iter() for child in parent}
    protected = []
    for node in root.iter():
        if (node.tag == "body" and node.get("name","").startswith(tuple(prefixes))) or node.tag == "camera":
            chain = []
            parent = parents.get(node)
            while parent is not None:
                chain.append([parent.tag, sorted(parent.attrib.items())])
                parent = parents.get(parent)
            protected.append([chain, _canonical(node)])
    compiler = root.find("compiler")
    compile_options = {} if compiler is None else {
        k:v for k,v in compiler.attrib.items() if k not in {"meshdir","texturedir","assetdir"}}
    defaults = []
    for tag in ("default","option","actuator","equality","contact","tendon","sensor","keyframe","size"):
        defaults += [_canonical(n) for n in root.findall(tag)]
    # Defaults can also reference robot meshes/materials implicitly.
    references = {"mesh":set(), "material":set(), "texture":set()}
    for default in root.findall("default"):
        for node in default.iter():
            for tag in references:
                if node.get(tag):
                    references[tag].add(node.get(tag))
    for node in root.findall("asset/material"):
        if node.get("name") in references["material"] and node.get("texture"):
            references["texture"].add(node.get("texture"))
    paths = asset_paths(bundle)
    for tag, names in references.items():
        for node in root.findall("asset/"+tag):
            if node.get("name") in names:
                path = paths.get((tag,node.get("name")))
                defaults.append([_canonical(node), sha(path) if path else None])
    return digest([protected, compile_options, defaults])

def _code_contract(bundle):
    bundle=Path(bundle)
    return {str(p.relative_to(bundle)):sha(p) for p in sorted(bundle.glob("*.py"))}

def _validate(source, candidate, prefixes):
    source=Path(source).resolve();candidate=Path(candidate).resolve()
    xml=ET.parse(candidate/"scene/scene.xml").getroot()
    if any(xml.iter("include")) or any(xml.iter("extension")) or any(xml.iter("plugin")):
        raise ValueError("Expand includes before submitting; runtime plugins are outside the artifact contract")
    if robot_contract(source,prefixes) != robot_contract(candidate,prefixes):
        raise ValueError("Asset candidate changes locked robot/controller/camera content")
    if _structure(source,prefixes) != _structure(candidate,prefixes):
        raise ValueError("Asset candidate changes robot hierarchy, camera mounts or solver structure")
    if _code_contract(source) != _code_contract(candidate):
        raise ValueError("Asset candidate changes executable runtime helpers")
    source_config=read(source/"runtime_config.json")
    candidate_config=read(candidate/"runtime_config.json")
    ignored={"scene_revision"}
    if {k:v for k,v in source_config.items() if k not in ignored} != {k:v for k,v in candidate_config.items() if k not in ignored}:
        raise ValueError("Asset candidate changes the runtime contract")
    for folder in ("episodes","reference"):
        original={p.name:sha(p) for p in (source/folder).glob("*.npz")}
        submitted={p.name:sha(p) for p in (candidate/folder).glob("*.npz")}
        if not original or original != submitted:
            raise ValueError("Asset candidates cannot alter episode resets or reference actions")
    for path in asset_paths(candidate).values():
        if not path.is_relative_to(candidate):
            raise ValueError("Asset candidate must be self-contained; no external asset symlinks")
    for path in candidate.rglob("*"):
        if path.is_symlink() and not path.resolve().is_relative_to(candidate):
            raise ValueError("Asset candidate contains an external symlink")
    files={str(p.relative_to(candidate)):sha(p) for p in sorted(candidate.rglob("*"))
           if p.is_file() and (p.relative_to(candidate).parts[0] in {"scene","episodes","reference"}
                               or p.suffix==".py")}
    return digest({"files":files,"structure":_structure(candidate,prefixes)})

def validate_artifact(source,candidate,project_directory,prefixes=("left_","right_")):
    candidate=Path(candidate).resolve()
    allowed=(Path(project_directory)/"artifacts").resolve()
    if not candidate.is_relative_to(allowed) or not candidate.is_dir():
        raise ValueError("Asset candidate must be staged in this project's artifacts directory")
    return _validate(source,candidate,prefixes)

def stage_artifact(source,candidate,project_directory,prefixes=("left_","right_")):
    import mujoco
    revision=validate_artifact(source,candidate,project_directory,prefixes)
    output=Path(project_directory)/"run/asset_candidates"/revision
    if not output.exists():
        staging=output.with_name(output.name+".staging")
        if staging.exists():
            shutil.rmtree(staging)
        try:
            snapshot(candidate,staging,controller_source=source)
            # Revalidate the owned snapshot before compilation: no source edit race.
            if _validate(source,staging,prefixes) != revision:
                raise ValueError("Artifact changed while being staged")
            model=mujoco.MjModel.from_xml_path(str(staging/"scene/scene.xml"))
            config=read(staging/"runtime_config.json");config["scene_revision"]=revision
            write(staging/"runtime_config.json",config)
            write(staging/"artifact.json",{"revision":revision,"nbody":model.nbody,
                  "ngeom":model.ngeom,"source":str(candidate)})
            staging.rename(output)
        except Exception:
            if staging.exists():
                shutil.rmtree(staging)
            raise
    elif _validate(source,output,prefixes) != revision:
        raise ValueError("Cached artifact integrity mismatch")
    return output,revision
