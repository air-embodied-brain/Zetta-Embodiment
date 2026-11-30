"""Rebuild the ten episode bundle with the user-supplied ARX physics contract."""
import argparse
import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MASSES = [.066982, 1.079500, .545340, .117140, .634880, .440890, .1166364, .1166364]
MOMENTS = [[.000030, .000070, .000090], [.000509891, .015990006, .016050103],
           [.000320578, .004221002, .004248420], [.000071498, .000212860, .000275643],
           [.000251529, .000820000, .000838471], [.000280, .000380, .000500],
           [.000036, .000054, .000054], [.000036, .000054, .000054]]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def numbers(x):
    return " ".join(format(float(v), ".17g") for v in np.ravel(x))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_xml(root, path):
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def load_old(path):
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    return model, data


def map_state(old_model, old_data, model):
    data = mujoco.MjData(model)
    for j in range(model.njnt):
        name = model.joint(j).name
        k = old_model.joint(name).id
        nq, nv = (7, 6) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else (4, 3) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL else (1, 1)
        qa, qb = int(model.jnt_qposadr[j]), int(old_model.jnt_qposadr[k])
        va, vb = int(model.jnt_dofadr[j]), int(old_model.jnt_dofadr[k])
        data.qpos[qa:qa+nq] = old_data.qpos[qb:qb+nq]
        data.qvel[va:va+nv] = old_data.qvel[vb:vb+nv]
    for i in range(1, 9):
        data.ctrl[model.actuator(f"right_joint{i}_motor").id] = data.qpos[model.jnt_qposadr[model.joint(f"right_joint{i}").id]]
    mujoco.mj_forward(model, data)
    return data


def patch_xml(root, old_model, old_data, seed_materials):
    root.set("model", "pickup_ten_episodes_arx_physics")
    root.find("compiler").set("inertiafromgeom", "false")
    option = root.find("option")
    option.attrib.update(timestep=numbers([1/600]), gravity="0 0 -9.81", integrator="implicitfast",
                         solver="Newton", iterations="80", tolerance="1e-9", cone="elliptic")
    materials = {m.get("name"): m for m in root.findall("asset/material")}
    restored = set()
    for body in root.findall(".//body"):
        name = body.get("name", "")
        if not name.startswith(("left_", "right_")):
            continue
        bid = old_model.body(name).id
        for geom in body.findall("geom"):
            material = geom.get("material")
            if material:
                materials[material].attrib.clear()
                materials[material].attrib.update(seed_materials[material])
                restored.add(material)
            contact = name in ("right_link7", "right_link8") and geom.get("name", "").startswith("c_")
            geom.set("contype", "1" if contact else "0")
            geom.set("conaffinity", "1" if contact else "0")
            if contact:
                # The md lists two sliding values, but omits a geom assignment.
                sliding = 1.2 if "foam" in geom.get("name", "") else .8
                geom.set("friction", numbers([sliding, .002, .0001]))
                geom.set("solref", "0.006 1")
                geom.set("condim", "4")
        if name.startswith("left_"):
            parent = int(old_model.body_parentid[bid])
            rotation = old_data.xmat[parent].reshape(3, 3)
            position = rotation.T @ (old_data.xpos[bid] - old_data.xpos[parent])
            local_rotation = rotation.T @ old_data.xmat[bid].reshape(3, 3)
            quaternion = np.zeros(4)
            mujoco.mju_mat2Quat(quaternion, local_rotation.ravel())
            body.set("pos", numbers(position))
            body.set("quat", numbers(quaternion))
            for joint in list(body.findall("joint")):
                body.remove(joint)
        elif name.startswith("right_link"):
            i = int(name.removeprefix("right_link"))
            body.set("gravcomp", "1")
            joint = body.find("joint")
            finger = i >= 7
            joint.attrib.update(range="0 0.049" if finger else "-10 10", limited="true",
                                damping="1" if finger else "0.2", armature="0.005" if finger else "0.02", frictionloss="0")
            inertial = body.find("inertial")
            inertial.attrib.clear()
            # Preserve the existing eigenframe. Match the ascending values in the
            # document to the existing model's descending principal-axis order.
            inertial.attrib.update(mass=numbers([MASSES[i-1]]), pos=numbers(old_model.body_ipos[bid]),
                                   quat=numbers(old_model.body_iquat[bid]), diaginertia=numbers(MOMENTS[i-1][::-1]))
    actuators = root.find("actuator")
    for actuator in list(actuators):
        name = actuator.get("joint", "")
        if name.startswith("left_"):
            actuators.remove(actuator)
            continue
        finger = int(name.removeprefix("right_joint")) >= 7
        actuator.attrib.pop("ctrlrange", None)
        actuator.attrib.update(kp="4000" if finger else "3000", kv="6" if finger else "70",
                              forcerange="-4 4" if finger else "-100 100", forcelimited="true", ctrllimited="false")
    for keyframe in list(root.findall("keyframe")):
        root.remove(keyframe)
    return restored


def physics_metadata(model, root):
    return {"authoritative_model": "scene.xml", "solver_options": dict(root.find("option").attrib),
            "active_robot_mass_kg_excluding_fixed_base": float(sum(model.body_mass[model.body(f'right_link{i}').id] for i in range(1,9))),
            "bodies": [{"name": model.body(i).name, "mass_kg": float(model.body_mass[i]),
                        "inertia_kg_m2": model.body_inertia[i].tolist(), "inertial_position_m": model.body_ipos[i].tolist(),
                        "inertial_quaternion_wxyz": model.body_iquat[i].tolist(), "gravity_compensation": float(model.body_gravcomp[i])}
                       for i in range(model.nbody)],
            "joints": [{"name": model.joint(i).name, "type": int(model.jnt_type[i]), "range": model.jnt_range[i].tolist(),
                        "damping": float(model.dof_damping[model.jnt_dofadr[i]]), "armature": float(model.dof_armature[model.jnt_dofadr[i]]),
                        "frictionloss": float(model.dof_frictionloss[model.jnt_dofadr[i]])} for i in range(model.njnt)],
            "actuators": [{"name": model.actuator(i).name, "kp": float(model.actuator_gainprm[i,0]),
                           "kv": float(-model.actuator_biasprm[i,2]), "forcerange": model.actuator_forcerange[i].tolist(),
                           "ctrllimited": bool(model.actuator_ctrllimited[i])} for i in range(model.nu)],
            "collision_parameters": [{"geom": model.geom(i).name, "friction": model.geom_friction[i].tolist(),
                                      "solref": model.geom_solref[i].tolist(), "solimp": model.geom_solimp[i].tolist(),
                                      "margin_m": float(model.geom_margin[i]), "condim": int(model.geom_condim[i]),
                                      "contype": int(model.geom_contype[i]), "conaffinity": int(model.geom_conaffinity[i])}
                                     for i in range(model.ngeom)]}


def build(source, seed, document, out):
    started = datetime.now().astimezone().isoformat()
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    out.mkdir(parents=True)
    for directory in ["scene", "episodes", "reference", "provenance", "validation"]:
        (out/directory).mkdir(exist_ok=True)
    shutil.copytree(source/"scene/assets", out/"scene/assets")
    for name in ["lighting.json", "cameras.json", "collections.json"]:
        shutil.copy2(source/"scene"/name, out/"scene"/name)
    cameras=read(out/"scene/cameras.json")
    cameras.update(fps=15,source_video_fps=30,fps_note="Observation rate at policy steps; camera geometry unchanged")
    write(out/"scene/cameras.json",cameras)
    for name in ["load_scene.py", "verify_scene_bundle.py", "requirements.txt"]:
        shutil.copy2(source/name, out/name)
    for file in (ROOT/"packaging/pickup_arx_physics").glob("*.py"):
        shutil.copy2(file, out/file.name)
    shutil.copy2(document, out/"provenance/arx_physics.md")
    shutil.copy2(source/"provenance/placements.json", out/"provenance/placements.json")
    shutil.copy2(Path(__file__), out/"provenance/build_arx_physics_bundle.py")
    seed_root = ET.parse(seed).getroot()
    seed_materials = {m.get("name"):dict(m.attrib) for m in seed_root.findall("asset/material")}
    config = read(source/"runtime_config.json")
    parent_revision = config["scene_revision"]
    config.update(control_hz=15, command_hz=60, physics_hz=600, environment_limit=600,
                  prediction_horizon=32, execute_actions=16, batch_chunk_limit=32, batch_action_limit=512,
                  parent_scene_revision=parent_revision, reference_source_hz=30,
                  initialization_policy="Preserve all per-episode physical qpos/qvel; left joints baked to static transforms")
    config["controller"] = {"source_arm":"right", "inactive_arm":"fixed_visual_bodies_without_joints",
        "finger_open_m":.044, "finger_closed_m":0., "gripper_policy_open":-3.4, "gripper_policy_closed":0.,
        "finger_target_formula":"-g * 0.044 / 3.4", "gripper_command_offset":0., "gripper_command_tolerance":1e-6,
        "filter_alpha":.35, "max_arm_change_rad":.035, "max_gripper_change":.08,
        "arm_jump_rejection_rad":.5, "gripper_jump_rejection":1.,
        "arm_interpolation":"quintic smoothstep across four command ticks", "gripper_interpolation":"direct at each command tick"}
    config["action"] = {"shape":[14], "order":"left 6 joints + gripper; right 6 joints + gripper",
                        "joint_units":"absolute radians", "gripper":"negative policy encoder [-3.4,0]",
                        "left_channels":"ignored; observation channels 0:7 are zero", "explicit_actuator_control_range":None}
    config["success_proxy"]["hold_control_steps"] = 8
    config["success_proxy"]["hold_duration_s"] = 8/15
    config["reference_frame_counts"] = {}
    config["source_reference_frame_counts"] = read(source/"runtime_config.json")["reference_frame_counts"]
    old_model, old_data = load_old(source/"episodes/episode_000000.xml")
    root = ET.parse(source/"scene/scene.xml").getroot()
    restored = patch_xml(root, old_model, old_data, seed_materials)
    save_xml(root, out/"scene/scene.xml")
    model = mujoco.MjModel.from_xml_path(str(out/"scene/scene.xml"))
    revision = hashlib.sha256((parent_revision + sha(document) + sha(out/"scene/scene.xml") + json.dumps(config,sort_keys=True)).encode()).hexdigest()
    config["scene_revision"] = revision
    provenance = {"started_at":started, "parent_scene_revision":parent_revision, "scene_revision":revision,
        "input_document_sha256":sha(document), "pre_refinement_xml_sha256":sha(seed),
        "source_bundle_manifest_sha256":sha(source/"manifest.json"), "episode_ids":config["episode_ids"],
        "source_materials":{n:seed_materials[n] for n in sorted(restored)},
        "initial_pose_decision":"User requested preserving each episode robot initial pose, including physical finger positions",
        "assumptions":[
            "The md omits inertial positions and quaternions. Existing per-body COM/eigenframes are retained; listed principal moments are matched to descending existing eigenvalue order. This does not establish equality with the unprovided source XML tensor.",
            "The md says approximately 49 mm finger travel; the new XML uses exactly 0.049 m.",
            "The md does not assign friction values to named geoms. Foam contacts use 1.2; hard extension/official-finger contacts use 0.8. Both use torsion0.002/rolling0.0001.",
            "The unspecified gripper command range tolerance is 1e-6 policy units; out-of-range commands are rejected beyond it.",
            "XML stores effective 600 Hz directly, avoiding a hidden override of the md's historical 960 Hz XML.",
            "Robot materials revert to the seed MuJoCo scalar materials; the md provides no material values.",
            "Raw30Hz next-state targets are sampled at every second interval endpoint for15Hz, with at most one source-frame terminal hold. Original actions remain bundled; old simulated trajectories are not reused.",
            "Recorded source gripper values extend to approximately -3.41993. The explicit offline replay adapter clips to [-3.4,0] and logs counts/magnitudes per episode; raw actions remain unchanged. The live VLA interface keeps its strict range check."],
        "gate_status":"User-requested parameter replacement; not an automatic refinement promotion",
        "inertial_frames":{f"right_link{i}":{"position_m":old_model.body_ipos[old_model.body(f'right_link{i}').id].tolist(),
                                            "quaternion_wxyz":old_model.body_iquat[old_model.body(f'right_link{i}').id].tolist(),
                                            "principal_moments_in_this_order":MOMENTS[i-1][::-1]} for i in range(1,9)}}
    write(out/"provenance/changes.json",provenance)
    write(out/"scene/materials.json",{"materials":[dict(x.attrib) for x in root.findall("asset/material")]})
    physics = physics_metadata(model,root)
    write(out/"scene/physics.json",physics)
    parameters = read(source/"scene/parameters.json")
    parameters.update(controller=config["controller"], solver=physics["solver_options"], scene_revision=revision,
                      calibration_status="ARX md values with disclosed inherited inertial frames; no new real-physics gate")
    by_body = {x["name"]:x for x in physics["bodies"]}
    geom_material = {g.get("name"):g.get("material") for g in root.findall(".//geom")}
    for link in parameters["links"]:
        if link["id"].startswith(("left_","right_")):
            for part in link["texture"]["parts"]:
                m=seed_materials[geom_material[part["geom"]]]
                part["rgba"] = [float(x) for x in m["rgba"].split()]
                part["roughness"] = 1-float(m["shininess"])
                part["mujoco_material"] = dict(m)
            link["physics"] = by_body[link["id"]]
            link["dynamic"] = link["id"].startswith("right_link")
            if link["id"].startswith("left_"):
                link["kinematic_mode"]="fixed_at_original_episode_initial_transform"
                bid=model.body(link["id"]).id
                link["rest_pose"]={"position":model.body_pos[bid].tolist(),"quaternion_wxyz":model.body_quat[bid].tolist()}
            if link["id"] not in ("right_link7","right_link8"):
                link["collision_geoms"]=[]
    parameters["package_note"]="Authoritative MJCF and compiled physics.json; preserves episode object placements. ARX overrides are not a passed refinement gate."
    write(out/"scene/parameters.json",parameters)
    collections=read(out/"scene/collections.json")
    link_lookup={link["id"]:link for link in parameters["links"]}
    for group in collections["groups"].values():
        for record in group:
            if record["id"].startswith(("left_","right_")):
                record["visual_parts"]=copy.deepcopy(link_lookup[record["id"]]["texture"]["parts"])
    write(out/"scene/collections.json",collections)
    index, comparisons = [], []
    for eid in config["episode_ids"]:
        xml = source/f"episodes/episode_{eid:06d}.xml"
        old_model,old_data=load_old(xml)
        ep_root=ET.parse(xml).getroot()
        patch_xml(ep_root,old_model,old_data,seed_materials)
        output=out/f"episodes/episode_{eid:06d}.xml"
        save_xml(ep_root,output)
        ep_model=mujoco.MjModel.from_xml_path(str(output))
        data=map_state(old_model,old_data,ep_model)
        for name in config["link_names"]:
            a,b=old_model.body(name).id,ep_model.body(name).id
            np.testing.assert_allclose(data.xpos[b],old_data.xpos[a],atol=1e-12,rtol=0)
            np.testing.assert_allclose(data.xmat[b],old_data.xmat[a],atol=1e-12,rtol=0)
        np.testing.assert_allclose(data.cam_xpos,old_data.cam_xpos,atol=1e-12,rtol=0)
        np.testing.assert_allclose(data.cam_xmat,old_data.cam_xmat,atol=1e-12,rtol=0)
        keyframe=ET.SubElement(ep_root,"keyframe")
        ET.SubElement(keyframe,"key",name="episode_initial_state",time="0",qpos=numbers(data.qpos),qvel=numbers(data.qvel),ctrl=numbers(data.ctrl))
        save_xml(ep_root,output)
        with np.load(source/f"episodes/episode_{eid:06d}.npz") as z:
            initial={k:z[k].copy() for k in z.files}
        with np.load(source/f"reference/episode_{eid:06d}.npz") as z:
            raw=z["reference_actions"].copy()
        indices=np.minimum(np.arange(1,len(raw),2),len(raw)-2)
        actions=raw[indices].copy();actions[:,:7]=0
        if not np.isfinite(actions).all():
            raise ValueError(f"Episode{eid}: source actions are nonfinite")
        preclip=actions[:,13].copy()
        actions[:,13]=np.clip(actions[:,13],-3.4,0)
        clipped=abs(preclip-actions[:,13])
        np.savez_compressed(out/f"reference/episode_{eid:06d}.npz",source_actions_30hz=raw,
                            source_action_indices=indices,policy_actions=actions,policy_action_time_s=np.arange(len(actions))/15)
        initial.update(initial_qpos=data.qpos.copy(),initial_qvel=data.qvel.copy(),initial_ctrl=data.ctrl.copy(),
                       reference_frames=np.array(len(actions)+1))
        np.savez_compressed(out/f"episodes/episode_{eid:06d}.npz",**initial)
        config["reference_frame_counts"][str(eid)]=len(actions)+1
        record=read(source/f"episodes/episode_{eid:06d}.json")
        record["scene_revision"]=revision
        record["actuator_controls"]={ep_model.actuator(i).name:float(data.ctrl[i]) for i in range(ep_model.nu)}
        record["controlled_joint_positions_rad_or_m"]={ep_model.joint(i).name:float(data.qpos[ep_model.jnt_qposadr[i]]) for i in range(ep_model.njnt) if ep_model.jnt_type[i] in [2,3]}
        for link in record["links"]:
            link["has_own_joint"]=bool(ep_model.body_jntnum[ep_model.body(link["id"]).id])
        record["robot_initialization_note"]="Physical qpos/qvel preserved from source episode; controls initialized to those positions. Left body poses baked; no left joints."
        write(out/f"episodes/episode_{eid:06d}.json",record)
        index.append({"episode_id":eid,"mjcf":f"episode_{eid:06d}.xml","metadata":f"episode_{eid:06d}.json","reset":f"episode_{eid:06d}.npz"})
        comparisons.append({"episode":eid,"all_body_poses_and_camera_poses_preserved":True,
                            "robot_initial_qpos":data.qpos[:8].tolist(),"policy_steps":len(actions),
                            "recorded_gripper_clipped_steps":int(np.count_nonzero(clipped)),
                            "recorded_gripper_max_clip_policy_units":float(clipped.max()),
                            "old_nq":old_model.nq,"new_nq":ep_model.nq,"new_nv":ep_model.nv,"new_nu":ep_model.nu})
    write(out/"episodes/index.json",{"episode_ids":config["episode_ids"],"episodes":index})
    write(out/"runtime_config.json",config)
    write(out/"validation/build_invariants.json",{"passed":True,"episodes":comparisons,"robot_materials_restored":len(restored)})
    (out/"readme.md").write_text(README,encoding="utf-8")
    (out/"task_progress.md").write_text(f"# task progress\n\n- Started {started}. Generated independent episodes0-9 with supplied ARX physics/control rules, seed robot materials, preserved initial robot/object/camera poses. Validation pending.\n",encoding="utf-8")
    print(json.dumps({"bundle":str(out),"scene_revision":revision,"restored_robot_materials":len(restored)},ensure_ascii=False))


README = '''# 十个 episode 场景包：arx physics

本包基于73a3a20f场景，保留episode0–9各自的机器人初始物理姿态、试管架位姿和试管卡槽，后排直径13/13/16.2/15mm、第三根蓝标、物体材质、相机安装及光照。按用户提供的provenance/arx_physics.md替换机器人动力学和控制规则，双臂材质恢复到refinement前版本。原包和正式gate主线未覆盖。

## 加载

Python3.12/3.13，`python -m pip install -r requirements.txt`。Linux无桌面GPU渲染设置`MUJOCO_GL=egl`，Windows不设置。

```python
from load_scene import load_scene
model, data = load_scene(8)
```

也可直接加载episodes/episode_000008.xml，并调用mj_resetDataKeyframe(model,data,0)、mj_forward(model,data)。所有资源均在scene/assets内；无需原仓库、数据集或Blender。XML直接采用600Hz有效物理频率，避免裸XML与运行时不一致。

## VLA接口

```python
from bench_env import PickUpTestTubeEnv
from policies import ActionChunkPolicy
env = PickUpTestTubeEnv(image_observations=True, max_steps=512)
obs, info = env.reset(options={"episode_id": 8})
# obs['proprio']为14维：左6关节+夹爪，右6关节+夹爪；左7维为0。
# obs['images']含front/left/right三路240x320 RGB。
# predict(obs)应返回(32,14)，每轮执行前16条，最多32个chunk。
# policy = ActionChunkPolicy(predict)
# policy.reset(obs)
# while True:
#     obs, reward, terminated, truncated, info = env.step(policy(obs))
#     if terminated or truncated: break
env.close()
```

14维action为绝对关节目标(rad)，左7维忽略。右夹爪g∈[-3.4,0]，每指目标`-g*0.044/3.4`米；-3.4张开44mm，0闭合0mm。夹爪读数为双指平均位移裁剪到0–44mm后逆映射，不再使用旧[0,1]映射、12.5mm闭合目标或2N限力，也不施加+0.9偏移。

策略15Hz；相对上一条命令进行0.35滤波，再限制每步关节变化0.035rad、夹爪0.08编码器单位；输出跳变阈值为0.5rad/1.0单位。手臂使用四次quintic smoothstep命令更新(60Hz)，夹爪在每次更新直接给目标；每命令10次物理步(600Hz)。环境上限600动作，标准32chunk批次最多512动作。只有右臂6hinge+2slide可动；左臂保留初始外观和相机姿态，移除关节/执行器/碰撞。

手臂kp/kv=3000/70、damping0.2、armature0.02、限力±100N·m；夹爪4000/6、1、0.005、±4N。关节范围±10rad和[0,0.049]m，无执行器ctrlrange限制；启用重力补偿。右臂活动子树质量3.1180048kg(不含固定base)。质量、主惯量、接触参数和求解器见scene/physics.json。

## 文档未指定的部分

- 文档未给惯性位置和四元数：保留原场景各link的COM和主惯性坐标系，将给定主惯量按对应轴排序写入。无法仅凭该md保证与其未附带XML具有完全相同的惯性张量。
- 文档未给每个接触geom的摩擦分配：泡棉取1.2，硬质延长件/原始指体取0.8；扭转/滚动0.002/0.0001，solref[0.006,1]、condim4。未提供的solimp、margin沿用原场景。
- 约49mm滑轨范围取0.049m；未指定的命令范围容差取1e-6编码器单位。材料回退依据保存在provenance/changes.json。
- 用户明确保留每个episode原有初始物理姿态，包括各指位移；因此没有套用文档中的单一初始角度或-3.322798初始编码器。保存的qvel也保留，不额外settle。

## 检查与回放

```sh
python verify_scene_bundle.py --render --output outputs/scene_checks.json
python verify.py --render --output outputs/contract_checks.json
python evaluate.py --policy recorded --episodes 0 1 2 3 4 5 6 7 8 9 --state-only --output outputs/recorded
python evaluate.py --policy your_module:make_policy --episodes 8 --max-steps 512 --output outputs/vla_8
```

reference/保存原始30Hz动作及15Hz抽样目标：选择每两个原始间隔的末端目标，末尾最多延长1个源帧；数据action是下一帧状态代理。原始夹爪读数最低约-3.41993，录制回放适配器显式裁剪到[-3.4,0]；逐段裁剪数和最大幅度见validation/build_invariants.json，raw动作未改。VLA接口仍严格检查范围。validation/记录新参数下的实际测试结果。新模拟轨迹单独重新解算；没有携带旧轨迹冒充新结果。策略执行期间只写actuator controls，不注入物体未来state。

这次是用户指定参数替换，不是通过新real/sim gate的promotion。回放稳定、参数一致和可加载不等于真实抓取成功或物理真实性；未运行训练好的VLA，也没有重新计算真机mask IoU/PSNR。穿透等实际结果以validation报告为准。
'''


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=ROOT/"deliverables/pickup_10_episode_scene_bundle")
    p.add_argument("--seed",type=Path,default=ROOT/"scenes/arx_x5_pick_tube/scene.xml")
    p.add_argument("--document",type=Path,required=True)
    p.add_argument("--output",type=Path,default=ROOT/"deliverables/pickup_10_episode_arx_physics")
    a=p.parse_args()
    build(a.source.resolve(),a.seed.resolve(),a.document.resolve(),a.output.resolve())


if __name__ == "__main__":
    main()
