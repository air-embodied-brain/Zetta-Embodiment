#!/usr/bin/env python3
"""Prepare a task-agnostic native Isaac rollout bundle from portable_scene.zip.

The ZIP is the authority for scene, robot calibration, reset state, cameras and
task metadata. This adapter never imports/rebuilds the scene through MJCF and
never infers task semantics from names. Missing or contradictory fields fail.
"""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, subprocess, zipfile
from pathlib import Path

SCHEMA = "arx.portable_scene.v1"
ROOM_SCHEMA = "arx.portable_scene.v2"
EXPECTED_SCHEMA = SCHEMA
PROFILE_DIR = Path(__file__).resolve().parents[2]/"robots/arx/pi05/profiles/lift_camera_baseline_v1"
REQUIRED = ("scene.usd", "model.xml", "isaacsim.json", "articulation.json", "mapping.json",
            "cameras.json", "metadata.json", "task.yaml", "pi05_backend.json",
            "pi05_execution.json", "reset_state.npz", "SHA256SUMS")

def sha(p: Path) -> str:
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20), b""): h.update(b)
    return h.hexdigest()

def safe_extract(z: zipfile.ZipFile, dst: Path):
    names=[]; total=0
    for i in z.infolist():
        n=Path(i.filename)
        if n.is_absolute() or ".." in n.parts or i.filename.endswith("/"):
            if i.filename.endswith("/"): continue
            raise ValueError(f"unsafe archive member: {i.filename}")
        if str(n) in names: raise ValueError(f"duplicate archive member: {i.filename}")
        names.append(str(n)); total += i.file_size
        if total > 20_000_000_000: raise ValueError("archive exceeds size limit")
    z.extractall(dst)

def verify_checksums(root: Path):
    sums=(root/"SHA256SUMS").read_text().splitlines()
    seen=set()
    for line in sums:
        if not line.strip(): continue
        digest,name=line.split(maxsplit=1); name=name.lstrip("*")
        p=root/name
        if not p.is_file(): raise ValueError(f"checksum file missing: {name}")
        if sha(p)!=digest: raise ValueError(f"checksum mismatch: {name}")
        seen.add(name)
    missing=[n for n in REQUIRED if n != "SHA256SUMS" and n not in seen]
    if missing: raise ValueError(f"required files absent from SHA256SUMS: {missing}")
    actual={p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.name!="SHA256SUMS"}
    unlisted=sorted(actual-seen)
    if unlisted: raise ValueError(f"files absent from SHA256SUMS: {unlisted[:20]}")

def json_file(root,name):
    p=root/name
    try: return json.loads(p.read_text())
    except Exception as e: raise ValueError(f"invalid JSON {name}: {e}") from e

def apply_calibrated_arm_control(manifest, calibration):
    from robots.arx.arm_control import calibration_arm_control
    manifest["arm_control"] = calibration_arm_control(calibration)
    from robots.arx.physics_contract import calibration_robot_physics
    manifest["robot_physics"] = calibration_robot_physics(calibration)
    return manifest

def validate_particle_fluids(root: Path, manifest: dict) -> list[dict]:
    """Validate and return fluid reset declarations without changing their data."""
    entries = manifest.get("particle_fluids", [])
    if not isinstance(entries, list):
        raise ValueError("particle_fluids must be a list")
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("particle_fluids entries must be objects")
        for key in ("system_prim", "particles_prim"):
            prim = entry.get(key)
            if not isinstance(prim, str) or not prim.startswith("/") or ".." in prim.split("/"):
                raise ValueError(f"invalid particle fluid {key}: {prim}")
        if entry["particles_prim"] in seen:
            raise ValueError("duplicate particle set")
        seen.add(entry["particles_prim"])
        member = entry.get("reset_file")
        relative = Path(member) if isinstance(member, str) else Path("/")
        path = (root / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError(f"invalid or missing particle fluid reset file: {member}")
        try:
            import numpy as np
            with np.load(path, allow_pickle=False) as state:
                positions, velocities = state["positions"], state["velocities"]
                for array in (positions, velocities):
                    if array.dtype.kind != "f" or array.ndim != 2 or array.shape[1] != 3 or not len(array) or not np.isfinite(array).all():
                        raise ValueError("particle state must be finite nonempty float Nx3")
                if positions.shape != velocities.shape:
                    raise ValueError("particle position/velocity counts differ")
        except Exception as exc:
            raise ValueError(f"invalid particle fluid reset payload {member}: {exc}") from exc
    return entries

def validate_room_contract(root: Path, metadata: dict, isaac: dict) -> dict:
    """Validate v2 room declarations before adapting its already-world-space scene."""
    roles = json_file(root, "scene_roles.json")
    adaptation = json_file(root, "scene_adaptation.json")
    if roles.get("schema_version") != "arx.scene_roles.v1":
        raise ValueError("unsupported room scene roles schema")
    role_map = roles.get("roles")
    required_roles = {"robot", "task", "supports", "background", "lighting"}
    if not isinstance(role_map, dict) or not required_roles.issubset(role_map):
        raise ValueError("room scene roles are incomplete")
    roots = []
    for role, paths in role_map.items():
        if not isinstance(paths, list) or (not paths and role != "review_cameras"):
            raise ValueError(f"room scene role {role} must have prim roots")
        for path in paths:
            if not isinstance(path, str) or not path.startswith("/") or ".." in path.split("/"):
                raise ValueError(f"invalid prim root in room scene role {role}: {path}")
            roots.append((role, path.rstrip("/")))
    for index, (left_role, left) in enumerate(roots):
        for right_role, right in roots[index + 1:]:
            if left_role != right_role and (left == right or left.startswith(right + "/") or right.startswith(left + "/")):
                raise ValueError(f"overlapping room role roots: {left} and {right}")
    if roles.get("physics_scene") != "/PhysicsScene":
        raise ValueError("unsupported room physics scene binding")
    if adaptation.get("schema_version") != "arx.scene_adaptation.v1":
        raise ValueError("unsupported room scene adaptation schema")
    delta = adaptation.get("lift_change", {})
    if delta.get("already_applied") is not True or abs(float(delta.get("delta_m", 0)) - 0.40) > 1e-6:
        raise ValueError("room lift adaptation must declare the already-applied +0.40 m reset")
    if abs(float(isaac.get("initial_joint_positions", {}).get("joint_lift", float("nan")))
           - float(delta.get("reset_position_m", float("inf")))) > 1e-5:
        raise ValueError("room lift reset disagrees with the applied lift adaptation")
    if isaac.get("reset_pose_frame") != "world" or not isinstance(isaac.get("initial_robot_pose"), dict):
        raise ValueError("room scene requires an explicit world-space robot reset")
    if metadata.get("schema_version") != ROOM_SCHEMA:
        raise ValueError("room metadata schema does not match portable_scene.v2")
    return {"roles": roles, "adaptation": adaptation}

def adapt_run_limits(task_doc, provenance, *, steps, actions_per_chunk):
    """Consumer run limits override producer fields with different semantics."""
    if steps < 1:
        raise ValueError("steps must be positive")
    if not 1 <= actions_per_chunk <= 32:
        raise ValueError("actions-per-chunk must be in [1,32]")
    provenance["producer_execution_steps"] = task_doc.get("execution_steps")
    provenance["producer_max_steps"] = task_doc.get("max_steps")
    task_doc["execution_steps"] = actions_per_chunk
    task_doc["max_steps"] = steps

def adapt_mapping(mapping: dict) -> tuple[dict, dict]:
    """Return the runtime 14-channel mapping and producer-only provenance."""
    runtime_keys={"schema_version","joint_names","actuator_names","finger_position_ranges"}
    if all(key in mapping for key in runtime_keys):
        return ({key:mapping[key] for key in runtime_keys},
                {key:value for key,value in mapping.items() if key not in runtime_keys})
    if mapping.get("schema_version") != SCHEMA or not isinstance(mapping.get("native_to_stage_joint"),dict):
        raise ValueError("unsupported robot mapping schema")
    stage=mapping["native_to_stage_joint"]
    try:
        channels=([[stage[f"left_arm_joint{i}"]] for i in range(1,7)]
                  + [[stage["left_catch_joint1"],stage["left_catch_joint2"]]]
                  + [[stage[f"right_arm_joint{i}"]] for i in range(1,7)]
                  + [[stage["right_catch_joint1"],stage["right_catch_joint2"]]])
    except KeyError as exc:
        raise ValueError(f"portable mapping is missing policy joint {exc.args[0]}") from exc
    travel=float(mapping.get("gripper",{}).get("maximum_per_catch_travel_m",0))
    if not 0 < travel <= 0.1:
        raise ValueError("portable mapping has invalid per-catch travel")
    return ({"schema_version":"arx.mujoco_mapping.v1", "joint_names":channels,
             "actuator_names":channels, "finger_position_ranges":[[0.0,travel],[0.0,travel]]},
            {key:value for key,value in mapping.items() if key not in runtime_keys})

def adapt_success_criterion(task_doc, raw_isaac, metadata):
    """Translate the portable, simulator-independent criterion to gateway schema.

    Missing criteria are intentionally unscored.  A declared but unknown
    evaluator is preserved as an explicit unsupported error for the caller.
    """
    raw = task_doc.get("success", task_doc.get("success_evaluation"))
    if raw is None:
        return {"evaluator": "unscored", "parameters": {}}, {"status": "missing"}
    if not isinstance(raw, dict):
        return {"evaluator": "unscored", "parameters": {}}, {
            "status": "unsupported_unscored", "reason": "criterion_not_object",
            "source_criterion": raw,
        }
    name = raw.get("evaluator")
    if name in (None, "unscored"):
        return {"evaluator": "unscored", "parameters": {}}, {"status": "declared_unscored"}
    if name in {"articulation_joint_and_support_v1", "lid_opening_threshold"}:
        params = dict(raw.get("parameters", {}))
        joint = params.get("joint_name", "lid_hinge")
        articulation = params.get("articulation_prim", raw_isaac.get("task_articulation_prim"))
        target = params.get("target_prim", raw_isaac.get("target_prims", {}).get("base"))
        support = params.get("support_prim", raw_isaac.get("support_prims", {}).get("table", "/World/Bodies/table"))
        if not articulation or not target or not support:
            return {"evaluator": "unscored", "parameters": {}}, {
                "status": "unsupported_unscored", "reason": "missing_articulation_target_or_support_binding",
                "source_criterion": raw,
            }
        return {"evaluator": "articulation_joint_and_support_v1", "parameters": {
            "articulation_prim": articulation, "joint_name": joint,
            "target_prim": target, "support_prim": support,
            "max_abs_joint_rad": float(params.get("max_abs_joint_rad", params.get("threshold_rad", 0.0872664626))),
            "support_min_offset_m": float(params.get("support_min_offset_m", -0.05)),
            "support_max_offset_m": float(params.get("support_max_offset_m", 0.20)),
            "support_xy_tolerance_m": float(params.get("support_xy_tolerance_m", 0.60)),
        }}, {"status": "adapted", "source_evaluator": name}
    if name == "water_pour_progress_v1":
        params = raw.get("parameters", {})
        required = {
            "kettle_prim", "cup_prim", "particles_prim", "kettle_lift_m",
            "fluid_fraction_in_cup", "cup_upright_tolerance_deg", "cup_lift_m",
            "cup_inside_floor_z_m", "cup_inside_wall_z_m", "cup_inside_rim_z_m",
            "cup_inside_floor_radius_m", "cup_inside_wall_radius_m",
            "cup_inside_rim_radius_m",
        }
        spill_fields = {"max_spilled_fraction", "spill_support_prim",
                        "spill_height_tolerance_m", "spill_dwell_seconds"}
        if not isinstance(params, dict) or set(params) not in (required, required | spill_fields):
            return {"evaluator": "unscored", "parameters": {}}, {
                "status": "unsupported_unscored", "reason": "invalid_water_progress_parameters",
                "source_criterion": raw,
            }
        if any(not isinstance(params[key], str) or not params[key].startswith("/")
               for key in ("kettle_prim", "cup_prim", "particles_prim")):
            return {"evaluator": "unscored", "parameters": {}}, {
                "status": "unsupported_unscored", "reason": "invalid_water_progress_bindings",
                "source_criterion": raw,
            }
        return {"evaluator": name, "parameters": params}, {
            "status": "adapted", "source_evaluator": name,
        }
    if name in {"pen_rack_progress_v1", "pen_tall_cup_progress_v2"}:
        params = raw.get("parameters", {})
        required = {"pen_prim", "rack_prim", "lift_height_m",
                    "min_rack_contact_points", "still_seconds",
                    "max_linear_speed_m_s", "max_angular_speed_rad_s"}
        if name == "pen_tall_cup_progress_v2":
            required = {"pen_prim", "rack_prim", "lift_height_m", "cup_origin_m",
                        "cup_half_xy_m", "cup_depth_m", "pen_half_length_m"}
        if not isinstance(params, dict) or set(params) != required:
            return {"evaluator": "unscored", "parameters": {}}, {
                "status": "unsupported_unscored", "reason": "invalid_pen_rack_progress_parameters",
                "source_criterion": raw,
            }
        if any(not isinstance(params[key], str) or not params[key].startswith("/")
               for key in ("pen_prim", "rack_prim")):
            return {"evaluator": "unscored", "parameters": {}}, {
                "status": "unsupported_unscored", "reason": "invalid_pen_rack_progress_bindings",
                "source_criterion": raw,
            }
        objects = raw_isaac.get("target_prims", {})
        if (params["pen_prim"] != objects.get("pen")
                or params["rack_prim"] != objects.get("pen_rack")):
            return {"evaluator": "unscored", "parameters": {}}, {
                "status": "unsupported_unscored", "reason": "pen_rack_binding_mismatch",
                "source_criterion": raw,
            }
        if name == "pen_rack_progress_v1":
            from scripts.deployment.migrate_pen_tall_cup import EVALUATOR, GEOMETRY
            params = {**GEOMETRY, **{key: params[key] for key in ("pen_prim", "rack_prim", "lift_height_m")}}
            return {"evaluator": EVALUATOR, "parameters": params}, {
                "status": "adapted", "source_evaluator": name,
            }
        return {"evaluator": name, "parameters": params}, {
            "status": "adapted", "source_evaluator": name,
        }
    return {"evaluator": "unscored", "parameters": {}}, {
        "status": "unsupported_unscored", "reason": "unsupported_evaluator",
        "source_evaluator": name, "source_criterion": raw,
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--archive",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--instruction",required=True)
    ap.add_argument("--steps",type=int,default=180)
    ap.add_argument("--actions-per-chunk",type=int,default=30)
    ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--inference-seed",type=int,default=42)
    ap.add_argument("--server-port",type=int,default=15594)
    ap.add_argument("--gateway-port",type=int,default=18105)
    ap.add_argument("--isaac-python",default=os.environ.get("ISAAC_PYTHON","python"))
    ap.add_argument("--robot-profile",type=Path,default=PROFILE_DIR/"robot_profile.json")
    ap.add_argument("--model-profile",type=Path,default=PROFILE_DIR/"model_profile.json")
    ap.add_argument("--checkpoint",type=Path,help="select and pin a local Pi0.5 export instead of the default model profile")
    ap.add_argument("--tokenizer",type=Path,default=Path(os.environ.get("PI05_TOKENIZER",str(Path.home()/".cache/openpi/big_vision/paligemma_tokenizer.model"))))
    a=ap.parse_args(); archive=a.archive.resolve(strict=True); out=a.output.resolve()
    robot_profile_path=a.robot_profile.resolve(strict=True); model_profile_path=a.model_profile.resolve(strict=True)
    robot_profile=json.loads(robot_profile_path.read_text()); model_profile=json.loads(model_profile_path.read_text())
    if a.checkpoint:
        from robots.arx.pi05.checkpoint_identity import checkpoint_profile
        model_profile=checkpoint_profile(a.checkpoint,a.tokenizer,model_profile)
    if robot_profile.get("schema_version")!="arx.pi05.robot_profile.v1" or robot_profile.get("robot")!="LIFT":
        raise ValueError("unsupported robot profile; expected arx.pi05.robot_profile.v1 for LIFT")
    if model_profile.get("schema_version")!="arx.pi05.model_profile.v1":
        raise ValueError("unsupported Pi0.5 model profile")
    repo=Path(__file__).resolve().parents[2]
    alignment=(repo/robot_profile["repository_inputs"]["alignment_archive"]).resolve(strict=True)
    if sha(alignment)!=robot_profile["repository_inputs"]["alignment_archive_sha256"]:
        raise ValueError("robot alignment archive does not match the pinned robot profile")
    calibration_source=Path(robot_profile["repository_inputs"]["camera_calibration"])
    if not calibration_source.is_absolute(): calibration_source=repo/calibration_source
    calibration_source=calibration_source.resolve(strict=True)
    if sha(calibration_source)!=robot_profile["repository_inputs"]["camera_calibration_sha256"]:
        raise ValueError("LIFT camera calibration does not match the pinned robot profile")
    if out.exists() and any(out.iterdir()): raise ValueError(f"output is not empty: {out}")
    if a.steps<1: raise ValueError("steps must be positive")
    if not 1 <= a.actions_per_chunk <= 32:
        raise ValueError("actions-per-chunk must be in [1,32]")
    out.mkdir(parents=True,exist_ok=True); source=out/"source"; source.mkdir()
    with zipfile.ZipFile(archive) as z: safe_extract(z,source)
    for n in REQUIRED:
        if not (source/n).is_file(): raise ValueError(f"portable schema missing {n}")
    verify_checksums(source)
    metadata=json_file(source,"metadata.json")
    producer_schema=metadata.get("schema_version", SCHEMA)
    if producer_schema != EXPECTED_SCHEMA:
        raise ValueError(f"this converter requires {EXPECTED_SCHEMA}, got {producer_schema}")
    if producer_schema == ROOM_SCHEMA:
        for name in ("scene_roles.json", "scene_adaptation.json", "contract.md"):
            if not (source/name).is_file():
                raise ValueError(f"portable v2 schema missing {name}")
    if (source/'parameterization.json').is_file():
        from parameterize_native_scene import validate_interface
        validate_interface(json_file(source, 'parameterization.json'))
    isaac=json_file(source,"isaacsim.json"); art=json_file(source,"articulation.json")
    room_contract = validate_room_contract(source, metadata, isaac) if producer_schema == ROOM_SCHEMA else None
    particle_fluids=validate_particle_fluids(source, isaac)
    physical_settings=json_file(source,"physical_settings.json") if (source/"physical_settings.json").is_file() else {}
    mapping=json_file(source,"mapping.json"); cameras=json_file(source,"cameras.json")
    meta=metadata; backend=json_file(source,"pi05_backend.json")
    # Producer execution/backend files are provenance-only. Consumer contracts
    # are generated below from the archive scene and pinned robot data.
    if isaac.get("schema_version") is None and all(
            key in isaac for key in ("stage", "articulation_prim", "initial_joint_positions",
                                     "initial_object_poses", "target_prims")):
        # Portable producer variant: camera bindings are named by view and the
        # schema tag is omitted. Convert only the known three-view form.
        views=isaac.get("cameras")
        if not isinstance(views,dict) or not all(k in views for k in ("front","left","right")):
            raise ValueError("portable Isaac manifest has incomplete camera bindings")
        isaac=dict(isaac, schema_version="arx.isaacsim.scene.v1", camera_prims={
            "front_rgb":views["front"], "left_rgb":views["left"], "right_rgb":views["right"]})
    if isaac.get("schema_version") not in (("arx.isaacsim.scene.v1", "arx.isaacsim.scene.v2") if producer_schema == ROOM_SCHEMA else ("arx.isaacsim.scene.v1",)):
        raise ValueError("unsupported Isaac schema")
    if art.get("schema_version")=="arx.articulation.v1":
        controllable_count=len(art.get("controllable_joints",[]))
    elif (art.get("schema_version")==SCHEMA and art.get("policy_joint_count")==16
          and isinstance(art.get("policy_joints"),list)):
        controllable_count=len(art["policy_joints"])
    else:
        raise ValueError("unsupported articulation schema")
    if controllable_count!=16: raise ValueError("expected 16 robot controllable joints")
    if backend.get("schema_version") != SCHEMA and backend.get("camera_sources") != model_profile.get("camera_sources"):
        raise ValueError("archive camera sources differ from selected Pi0.5 model profile")
    if not isaac.get("initial_joint_positions") or not isaac.get("initial_object_poses"):
        raise ValueError("native reset manifest is incomplete")
    calibration_manifest=json.loads(calibration_source.read_text())
    calibrated_right_signs=calibration_manifest.get("robot",{}).get("motion_conversion",{}).get("right_signs")
    if "right_signs" not in isaac and "right_arm_signs" not in isaac and not calibrated_right_signs:
        raise ValueError("robot joint sign mapping is absent")
    # Copy the native scene and all declared runtime inputs without mutation.
    bundle=out/"episode_000000"; bundle.mkdir()
    for n in REQUIRED:
        shutil.copy2(source/n,bundle/n)
    if room_contract:
        for n in ("scene_roles.json", "scene_adaptation.json"):
            shutil.copy2(source/n, bundle/n)
    # Preserve all scene-local dependencies. Large editable/source artifacts
    # remain in source/ and are not runtime inputs.
    for dependency_dir in ("assets", "fluid", "robot"):
        if (source/dependency_dir).is_dir():
            shutil.copytree(source/dependency_dir,bundle/dependency_dir,dirs_exist_ok=True)
    if (source/'parameterization.json').is_file():
        shutil.copy2(source/'parameterization.json', bundle/'parameterization.json')
    calibration_member=robot_profile["archive_inputs"]["calibration"]
    urdf_member=robot_profile["archive_inputs"]["urdf"]
    if not (source/calibration_member).is_file(): raise ValueError(f"robot profile calibration is missing: {calibration_member}")
    if not (source/urdf_member).is_file(): raise ValueError(f"robot profile URDF is missing: {urdf_member}")
    shutil.copytree(source/"calibration",bundle/"calibration")
    (bundle/Path(urdf_member).parent).mkdir(parents=True,exist_ok=True)
    shutil.copy2(source/urdf_member,bundle/urdf_member)
    archive_calibration_sha256=sha(bundle/calibration_member)
    shutil.copy2(calibration_source,bundle/calibration_member)
    shutil.copy2(bundle/calibration_member,bundle/"lift_calibration.json")
    (bundle/"camera_calibration_provenance.json").write_text(json.dumps({
        "schema_version":"arx.camera_calibration_provenance.v1",
        "source":"robot_profile.repository_inputs.camera_calibration",
        "selected_sha256":sha(calibration_source),
        "archive_member":calibration_member,
        "archive_sha256":archive_calibration_sha256,
        "archive_replaced":archive_calibration_sha256 != sha(calibration_source)
    },indent=2)+"\n")
    calibration=json_file(bundle, calibration_member)
    if calibration.get("schema_version") != "pen_lift_scene_calibration_camera_variants_v1":
        raise ValueError("unsupported LIFT camera calibration schema")
    reference=calibration.get("shared_reference_rgb_intrinsics", {})
    if reference.get("width") != 640 or reference.get("height") != 360:
        raise ValueError("LIFT RGB reference geometry must be 640x360")
    for view in ("front", "left", "right"):
        camera=calibration.get("cameras", {}).get(view, {})
        if not camera.get("parent_link_normalized") or len(camera.get("T_parent_from_optical_camera", [])) != 4:
            raise ValueError(f"incomplete camera extrinsics for {view}")
        geometry=camera.get("recorded_rgb_geometry", {})
        if geometry.get("reference_intrinsics") != "shared_reference_rgb_intrinsics" or len(geometry.get("recorded_pixel_from_reference_pixel", [])) != 3:
            raise ValueError(f"incomplete recorded RGB mapping for {view}")
    mapping_runtime,mapping_extras=adapt_mapping(mapping)
    (bundle/"mapping_provenance.json").write_text(json.dumps(mapping_extras,indent=2)+"\n")
    (bundle/"mapping.json").write_text(json.dumps(mapping_runtime,indent=2)+"\n")
    # Normalize the producer's camera/object-binding manifest to the strict
    # native Isaac runtime schema. All semantic bindings come from the ZIP.
    raw_isaac=isaac
    targets=raw_isaac.get("target_prims",{})
    if not isinstance(targets,dict) or not targets: raise ValueError("no declared task target prims")
    task_root=raw_isaac.get("task_articulation_prim")
    if task_root:
        target_prim=task_root
    elif len(targets)==1:
        target_prim=next(iter(targets.values()))
    elif raw_isaac.get("contact_target_id") in targets:
        target_prim=targets[raw_isaac["contact_target_id"]]
    else:
        raise ValueError("multiple targets without task articulation require an explicit contact_target_id")
    finger_map=raw_isaac.get("finger_prims",{})
    right_pair=mapping_runtime["joint_names"][-1]
    finger_prims=[]
    for joint_name in right_pair:
        link=joint_name.replace("_joint", "_link")
        # Use the declared robot link alias from metadata when available.
        logical=meta.get("logical_body_map",{})
        finger_ids=robot_profile["joint_conventions"]["right_finger_logical_ids"]
        link=logical.get(finger_ids[0] if joint_name==right_pair[0] else finger_ids[1],link)
        if link in finger_map:
            finger_prims.append(finger_map[link])
            continue
        portable_links=mapping.get("link_prims",{})
        side="right" if joint_name.startswith("right_") else "left"
        catch="left" if joint_name==right_pair[0] and side=="right" else None
        if side=="left":
            catch="left" if joint_name==right_pair[0] else "right"
        elif catch is None:
            catch="right"
        prim=portable_links.get(f"{side}_arm_{catch}_catch")
        if not prim: raise ValueError(f"no prim binding for mapped gripper link {link}")
        finger_prims.append(prim)
    object_poses={}
    articulations=[]
    if task_root:
        base_name=task_root.rsplit("/",1)[-1]
        pose_key=next((k for k in raw_isaac.get("initial_object_poses",{}) if k==base_name),None)
        if pose_key is None: raise ValueError("task articulation root has no matching reset pose")
        pose=raw_isaac["initial_object_poses"][pose_key]
        articulations=[{"prim_path":task_root,"position":pose.get("position_m",pose.get("position")),
          "quaternion_wxyz":pose["quaternion_wxyz"],"initial_joint_positions":raw_isaac.get("task_joint_positions",{})}]
    for logical_id,pose in raw_isaac.get("initial_object_poses",{}).items():
        if logical_id==task_root.rsplit("/",1)[-1] if task_root else False: continue
        if not isinstance(pose,dict) or "quaternion_wxyz" not in pose: continue
        prim=targets.get(logical_id)
        if not prim: raise ValueError(f"reset pose {logical_id!r} has no target_prims binding")
        object_poses[prim]={"position":pose.get("position_m",pose.get("position")),"quaternion_wxyz":pose["quaternion_wxyz"]}
    task_object_prims={}
    for logical_id,prim in targets.items():
        if not isinstance(logical_id,str) or not isinstance(prim,str) or not prim.startswith('/'):
            raise ValueError('task object IDs must map to absolute USD prim paths')
        task_object_prims[logical_id]=prim
    right_camera_prim=raw_isaac["camera_prims"]["right_rgb"]
    gripper_reference_prim=str(Path(right_camera_prim).parent)
    if not gripper_reference_prim.startswith('/') or gripper_reference_prim == '/':
        raise ValueError("right wrist camera must have an absolute parent prim")
    normalized={"schema_version":"arx.isaacsim.scene.v1","stage":raw_isaac["stage"],
      "articulation_prim":raw_isaac["articulation_prim"],"joint_names":mapping_runtime["joint_names"],
      "camera_prims":raw_isaac["camera_prims"],"camera_calibration":calibration_member,
      "target_prim":target_prim,"finger_prims":finger_prims,
      "gripper_reference_prim":gripper_reference_prim,
      "object_prims":list(object_poses),"task_object_prims":task_object_prims,
      "task_articulations":articulations,
      "initial_joint_positions":raw_isaac["initial_joint_positions"],"initial_object_poses":object_poses,
      "physics_dt":raw_isaac.get("physics_dt",physical_settings.get("physics_dt")),
      "rendering_dt":raw_isaac.get("rendering_dt",1.0/60.0),
      "commands_per_action":1,"physics_steps_per_command":15,
      "finger_joint_signs":[[-1,1],[-1,1]]}
    if room_contract:
        normalized["initial_robot_pose"] = raw_isaac["initial_robot_pose"]
        normalized["reset_pose_frame"] = "world"
        if "auxiliary_joint_hold" in raw_isaac:
            normalized["auxiliary_joint_hold"] = raw_isaac["auxiliary_joint_hold"]
    if particle_fluids:
        normalized["particle_fluids"] = particle_fluids
        for fluid in particle_fluids:
            member = fluid["reset_file"]
            destination = bundle / member
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / member, destination)
    apply_calibrated_arm_control(normalized, calibration)
    (bundle/"isaacsim.json").write_text(json.dumps(normalized,indent=2)+"\n")
    isaac_env=dict(os.environ,OMNI_KIT_ACCEPT_EULA="Y",ISAACSIM_ACCEPT_EULA="Y")
    fix_command=[a.isaac_python,str(Path(__file__).with_name("fix_arx_lift_and_finger_reset.py"))]
    if room_contract:
        fix_command.extend(["--joint-root",str(Path(raw_isaac["articulation_prim"]).parent).rsplit("/Bodies",1)[0]+"/Joints",
                            "--lock-lift-only", "--validate-room-roles"])
    fix_command.append(str(bundle))
    subprocess.run(fix_command, check=True,env=isaac_env)
    if room_contract:
        fixed_cfg = json_file(bundle, "isaacsim.json")
        if ("joint_lift" not in fixed_cfg.get("fixed_joint_positions", {})
                or "joint_lift" in fixed_cfg.get("initial_joint_positions", {})
                or "joint_lift" in fixed_cfg.get("auxiliary_joint_hold", {})):
            raise ValueError("room scene conversion did not mechanically lock joint_lift")
    # The current execution verifier binds scene.xml in both backends, although
    # Isaac loads scene.usd. Keep an immutable source MJCF copy for provenance;
    # it is not imported or used to author runtime physics.
    shutil.copy2(source/"model.xml",bundle/"scene.xml")
    # Convert the producer's descriptive backend manifest into the strict
    # consumer contract expected by the gateway.
    # Producers currently serialize JSON in task.yaml, but the contract permits YAML.
    task_text=(bundle/"task.yaml").read_text()
    try:
        task_doc=json.loads(task_text)
    except json.JSONDecodeError:
        import yaml
        task_doc=yaml.safe_load(task_text)
    if not isinstance(task_doc,dict): raise ValueError("task.yaml must contain a mapping")
    task_doc["instruction"]=a.instruction
    producer_task_schema=task_doc.get("schema_version")
    task_doc["schema_version"]="zetta_arx_task_v1"
    producer_name=task_doc.get("name",task_doc.get("task_id","portable_scene"))
    if not isinstance(task_doc.get("name"),str) or not task_doc["name"].strip():
        task_doc["name"]=str(producer_name)
    if not isinstance(task_doc.get("display_name"),str) or not task_doc["display_name"].strip():
        task_doc["display_name"]=str(producer_name)
    if not isinstance(task_doc.get("starting_scenes"),dict):
        extras_starting_scenes=task_doc.get("starting_scenes")
        task_doc["starting_scenes"]={"selection":"fixed","default_scene_id":"portable_scene",
                                      "allowed_scene_ids":["portable_scene"]}
    else:
        extras_starting_scenes=None
    supported={"schema_version","task_id","name","display_name","instruction",
               "start_state","execution_steps","max_steps","control",
               "starting_scenes","success","failure"}
    extras={k:v for k,v in task_doc.items() if k not in supported}
    if extras_starting_scenes is not None:
        extras["producer_starting_scenes"]=extras_starting_scenes
    if producer_task_schema is not None:
        extras["producer_task_schema_version"]=producer_task_schema
    adapt_run_limits(task_doc, extras, steps=a.steps, actions_per_chunk=a.actions_per_chunk)
    try:
        producer_task_id=int(task_doc.get("task_id", 0))
    except (TypeError,ValueError):
        producer_task_id=None
    if producer_task_id not in range(7):
        extras["producer_task_id"] = task_doc.get("task_id")
        task_doc["task_id"] = 0
    if isinstance(task_doc.get("start_state"), list) and len(task_doc["start_state"]) != 14:
        extras["producer_start_state"] = task_doc["start_state"]
    q=raw_isaac["initial_joint_positions"]; channels=mapping_runtime["joint_names"]
    state=[float(q[channels[i][0] if isinstance(channels[i],list) else channels[i]])
           for i in list(range(6))+list(range(7,13))]
    maximum=float(mapping_runtime["finger_position_ranges"][0][1])
    for index in (6,13):
        pair=channels[index]; magnitude=sum(abs(float(q[n])) for n in pair)/len(pair)
        state.insert(index, -3.4*magnitude/maximum)
    extras["producer_start_state"] = task_doc.get("start_state")
    task_doc["start_state"]=state
    success, success_report = adapt_success_criterion(task_doc, raw_isaac, meta)
    failure=task_doc.get("failure", task_doc.get("failure_evaluation", {"evaluator":"nonfinite_state","parameters":{}}))
    extras["producer_success_evaluation"]=task_doc.get("success", task_doc.get("success_evaluation"))
    extras["success_criterion_adaptation"]=success_report
    if failure is not None: extras["producer_failure_evaluation"]=failure
    task_doc["success"]=success
    task_doc["failure"]={"evaluator":"nonfinite_state","parameters":{}}
    task_doc={k:v for k,v in task_doc.items() if k in supported}
    (bundle/"task_provenance.json").write_text(json.dumps(extras,indent=2)+"\n")
    task_text=json.dumps(task_doc,indent=2)+"\n"
    (bundle/"task.yaml").write_text(task_text)
    # Rebind the generated task and backend contracts after the explicit
    # instruction is applied. The producer ZIP remains immutable in source/.
    # Generate the execution profile from this archive's calibration/reset and
    # the pinned robot alignment package. No previous task run is consulted.
    if a.checkpoint:
        model_profile_path=out/"model_profile.json"
        model_profile_path.write_text(json.dumps(model_profile,indent=2)+"\n")
    subprocess.run([a.isaac_python,str(Path(__file__).with_name("prepare_pi05_lift_profile.py")),
                    "--bundle",str(bundle),"--alignment",str(alignment),
                    "--robot-profile",str(robot_profile_path),"--model-profile",str(model_profile_path)],
                   check=True,env=isaac_env)
    execution=json_file(bundle,"pi05_execution.json")
    backend=json_file(bundle,"pi05_backend.json")
    backend["model"]=model_profile["model"]
    execution["task_sha256"]=sha(bundle/"task.yaml")
    execution["scene_xml_sha256"]=sha(bundle/"scene.xml")
    execution["mapping_sha256"]=sha(bundle/"mapping.json")
    execution["simulator_files_sha256"].update({n:sha(bundle/n) for n in ("metadata.json","reset_state.npz","scene.usd","isaacsim.json")})
    (bundle/"pi05_execution.json").write_text(json.dumps(execution,indent=2)+"\n")
    backend["execution_config_sha256"]=sha(bundle/"pi05_execution.json")
    (bundle/"pi05_backend.json").write_text(json.dumps(backend,indent=2)+"\n")
    # Validate using the same strict contracts as the runtime, under the
    # supplied simulator Python (plain system Python may lack numpy/Pydantic).
    validation_code=(
      "import sys; from pathlib import Path; from robots.arx.contracts import load_task_manifest; "
      "from robots.arx.isaacsim_scene import load_isaac_scene; from robots.arx.mujoco_mapping import MujocoMapping; "
      "from robots.arx.gateway.policy import load_policy_contract; from robots.arx.pi05.execution import load_execution; "
      "p=Path(sys.argv[1]); load_task_manifest(p/'task.yaml'); load_isaac_scene(p/'isaacsim.json'); "
      "MujocoMapping.from_json(p/'mapping.json'); c=load_policy_contract(p/'pi05_backend.json'); "
      "load_execution(c).environment_options(p,p/'mapping.json',p/'task.yaml','isaacsim'); print('STRICT_RUNTIME_CONTRACTS_VALID')")
    subprocess.run([a.isaac_python,"-c",validation_code,str(bundle)],check=True,env=isaac_env)
    # Seal the adapted episode, not the immutable producer ZIP checksum list.
    # This includes the fixed-lift USD, generated contracts and calibration evidence.
    checksum_lines=[]
    for path in sorted(p for p in bundle.rglob("*") if p.is_file() and p.name!="SHA256SUMS"):
        checksum_lines.append(f"{sha(path)}  {path.relative_to(bundle).as_posix()}\n")
    (bundle/"SHA256SUMS").write_text("".join(checksum_lines))
    verify_checksums(bundle)
    # Runtime trial is generated from the sealed bundle. The rollout runner
    # requires a model contract and native Isaac backend; no task names occur.
    # RuntimeLimits uses positive bounded integers even for baseline mode;
    # successful calibration-v1 trials reserve one recovery slot.
    limits={"max_steps":a.steps,"max_decisions":100,"max_recoveries":1,
            # Match the validated calibration-v1 rollout envelope; the idle
            # deadline must exceed gateway reconciliation and agent teardown.
            "operation_timeout_s":240,"critic_timeout_s":10,"idle_agent_timeout_s":300,
            "lease_timeout_s":30,"shutdown_timeout_s":30}
    (out/"runtime_limits.json").write_text(json.dumps(limits,indent=2)+"\n")
    trial={"schema_version":"arx.rollout.trial.v1","trial_id":"portable-native-001","mode":"baseline",
      "environment":{"scene":str(bundle),"mapping":str(bundle/"mapping.json"),"task":str(bundle/"task.yaml"),
       "model_contract":str(bundle/"pi05_backend.json"),"seed":a.seed},
      "vla":{"host":"127.0.0.1","port":a.server_port,"inference_seed":a.inference_seed},
      "gateway":{"python":a.isaac_python,"host":"127.0.0.1","port":a.gateway_port,"runtime_limits":str(out/"runtime_limits.json")},
      "runner_limits":{"startup_timeout_s":600,"episode_timeout_s":7200,"reconciliation_timeout_s":250,
       "shutdown_timeout_s":30,"heartbeat_interval_s":1,"max_tool_attempts":(a.steps+a.actions_per_chunk-1)//a.actions_per_chunk+2,
       "max_agent_calls":1,"max_recovery_agent_calls":1,"max_contract_retries":0},"evaluation":"none"}
    (out/"trial.json").write_text(json.dumps(trial,indent=2)+"\n")
    checks=["archive_checksums","native_manifest","reset_manifest","camera_calibration_hash","camera_binding","robot_mapping","trial_generated"]
    if room_contract:
        checks.extend(["room_role_isolation", "world_reset_and_lift_consistency"])
    report={"schema_version":"arx.native.adaptation_report.v1","status":"ready","input_archive":str(archive),"input_archive_sha256":sha(archive),"portable_schema":producer_schema,"robot_profile":meta.get("calibration_file"),"camera_calibration_sha256":sha(calibration_source),"task_instruction":a.instruction,"native_scene_preserved":True,"checks":checks}
    (out/"adaptation_report.json").write_text(json.dumps(report,indent=2)+"\n")
    profile_builder=Path(__file__).with_name("prepare_pi05_lift_profile.py")
    files={p.relative_to(out).as_posix():sha(p) for p in out.rglob("*") if p.is_file() and p.name not in {"execution.lock.json","READY.json"}}
    reset_adapter=Path(__file__).with_name("fix_arx_lift_and_finger_reset.py")
    lock={"schema_version":"arx.native.execution_lock.v1","input_archive_sha256":sha(archive),"robot_alignment_sha256":sha(alignment),"camera_calibration_sha256":sha(calibration_source),"robot_profile_sha256":sha(robot_profile_path),"model_profile_sha256":sha(model_profile_path),"adapter_sha256":sha(Path(__file__)),"profile_builder_sha256":sha(profile_builder),"reset_adapter_sha256":sha(reset_adapter),"adapter_schema":producer_schema,"files":files,"instruction":a.instruction,"steps":a.steps,"actions_per_chunk":a.actions_per_chunk}
    (out/"execution.lock.json").write_text(json.dumps(lock,indent=2,sort_keys=True)+"\n")
    (out/"READY.json").write_text(json.dumps({"status":"ready","execution_lock_sha256":sha(out/"execution.lock.json"),"bundle":str(bundle)},indent=2)+"\n")
    print(json.dumps({"status":"ready","output":str(out),"trial":str(out/"trial.json")}))
if __name__=="__main__": main()
