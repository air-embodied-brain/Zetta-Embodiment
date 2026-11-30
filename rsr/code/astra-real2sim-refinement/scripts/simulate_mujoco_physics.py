"""Integrate rigid task dynamics; object poses are initialized exactly once."""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import mujoco
import numpy as np


def set_control(model, data, controls, index, fraction=0.0, open_gripper=False):
    following = min(index + 1, len(controls["targets"]) - 1)
    data.ctrl[:] = controls["targets"][index] * (1 - fraction) + controls["targets"][following] * fraction
    if open_gripper:
        for actuator in range(model.nu):
            joint = model.actuator_trnid[actuator, 0]
            if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_SLIDE:
                data.ctrl[actuator] = model.jnt_range[joint, 1]
    for column, name in enumerate(controls["mocap_names"]):
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(name))
        mocap = model.body_mocapid[body]
        first, second = controls["mocap_poses"][index, column], controls["mocap_poses"][following, column]
        data.mocap_pos[mocap] = first[:3] * (1 - fraction) + second[:3] * fraction
        q1, q2 = first[3:], second[3:]
        quaternion = q1 * (1 - fraction) + q2 * (1 if q1 @ q2 >= 0 else -1) * fraction
        data.mocap_quat[mocap] = quaternion / np.linalg.norm(quaternion)


def gravity_probe(model, source_data, free_joints):
    target = free_joints[0]
    data = mujoco.MjData(model)
    data.qpos[:] = source_data.qpos
    data.ctrl[:] = source_data.ctrl
    data.mocap_pos[:] = source_data.mocap_pos
    data.mocap_quat[:] = source_data.mocap_quat
    qadr = model.jnt_qposadr[target]
    dadr = model.jnt_dofadr[target]
    data.qpos[qadr + 2] += 2
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    initial_z = float(data.qpos[qadr + 2])
    initial_acceleration = float(data.qacc[dadr + 2])
    steps = round(.1 / model.opt.timestep)
    for _ in range(steps):
        mujoco.mj_step(model, data)
    elapsed = steps * model.opt.timestep
    displacement = float(data.qpos[qadr + 2] - initial_z)
    expected = -.5 * 9.81 * elapsed**2
    result = {"raised_body": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.jnt_bodyid[target]),
              "duration_s": elapsed, "initial_acceleration_z": initial_acceleration,
              "actual_displacement_z_m": displacement, "expected_freefall_z_m": expected,
              "passed": abs(initial_acceleration + 9.81) < 1e-4 and abs(displacement - expected) < .002}
    if not result["passed"]:
        raise ValueError("Gravity probe failed: " + str(result))
    return result


def simulate(directory, frames=None, open_gripper=False):
    report = json.loads((directory / "physics_model.json").read_text())
    model = mujoco.MjModel.from_xml_path(str(directory / "model.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    controls = np.load(directory / "controls.npz")
    count = min(frames or report["frames"], report["frames"])
    free_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body["name"]) for body in report["free_bodies"]]
    free_joints = [int(model.body_jntadr[body]) for body in free_ids]
    gravity = gravity_probe(model, data, free_joints)
    steps_per_frame = round(1 / report["fps"] / model.opt.timestep)
    if abs(steps_per_frame * model.opt.timestep - 1 / report["fps"]) > 1e-10:
        raise ValueError("Non-integral simulation substeps")
    owner = {}
    for body in range(model.nbody):
        parent = body
        while parent not in free_ids and parent:
            parent = model.body_parentid[parent]
        owner[body] = int(parent) if parent in free_ids else None
    qposes = np.empty((count, model.nq))
    qvels = np.empty((count, model.nv))
    body_poses = np.empty((count, len(free_ids), 7))
    all_body_poses = np.empty((count, model.nbody, 7))
    mocap_positions = np.empty((count, model.nmocap, 3))
    mocap_quaternions = np.empty((count, model.nmocap, 4))
    contact_frames = []
    max_penetration, max_speed = 0.0, 0.0
    max_force = np.zeros(model.nu)
    force = np.zeros(6)
    per_body_contacts = defaultdict(int)
    initial_positions = data.qpos.copy()
    start = time.monotonic()
    set_control(model, data, controls, 0, open_gripper=open_gripper)
    settle_penetration = 0.0
    for _ in range(round(.25 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        max_force = np.maximum(max_force, np.abs(data.actuator_force))
        settle_penetration = max(settle_penetration, max((-float(c.dist) for c in data.contact), default=0))
    settle_shift = {record["name"]: float(np.linalg.norm(data.qpos[model.jnt_qposadr[joint]:model.jnt_qposadr[joint]+3] - initial_positions[model.jnt_qposadr[joint]:model.jnt_qposadr[joint]+3])) for record,joint in zip(report["free_bodies"],free_joints)}
    data.time = 0
    penetration_event = None
    for index in range(count):
        frame_pairs = defaultdict(float)
        if index:
            for step in range(steps_per_frame):
                set_control(model, data, controls, index - 1, (step + 1) / steps_per_frame, open_gripper)
                mujoco.mj_step(model, data)
                max_force = np.maximum(max_force, np.abs(data.actuator_force))
                max_speed = max(max_speed, float(np.max(np.abs(data.qvel))))
                for contact_index in range(data.ncon):
                    contact = data.contact[contact_index]
                    if -float(contact.dist) > max_penetration:
                        max_penetration = -float(contact.dist)
                        penetration_event = {"frame": index, "time_s": float(data.time),
                            "geoms": [mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,g) for g in (contact.geom1,contact.geom2)],
                            "bodies": [mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,model.geom_bodyid[g]) for g in (contact.geom1,contact.geom2)]}
                    if contact.dist < .00005:
                        mujoco.mj_contactForce(model, data, contact_index, force)
                        a,b = [int(model.geom_bodyid[geom]) for geom in (contact.geom1,contact.geom2)]
                        label_a = mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,owner[a] or a)
                        label_b = mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,owner[b] or b)
                        frame_pairs[" / ".join(sorted([label_a,label_b]))] = max(frame_pairs[" / ".join(sorted([label_a,label_b]))],float(force[0]))
                        for candidate in (owner[a],owner[b]):
                            if candidate:
                                per_body_contacts[candidate] += 1
        mujoco.mj_forward(model,data)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all() or any(warning.number for warning in data.warning):
            raise RuntimeError(f"Unstable simulation at frame {index}; warning counters={[warning.number for warning in data.warning]}")
        if np.max(np.abs(data.qpos)) > 100:
            raise RuntimeError("Body escaped model bounds")
        qposes[index],qvels[index] = data.qpos,data.qvel
        all_body_poses[index,:,:3],all_body_poses[index,:,3:] = data.xpos,data.xquat
        body_poses[index] = all_body_poses[index,free_ids]
        mocap_positions[index],mocap_quaternions[index] = data.mocap_pos,data.mocap_quat
        contact_frames.append(dict(frame_pairs))
        if index % 150 == 0:
            print("SIMULATED",report["task"],index,"/",count,"contacts",data.ncon,"max penetration mm",round(max_penetration*1000,3),flush=True)
    output_name = "ablation_open" if open_gripper else "dynamics"
    np.savez_compressed(directory/(output_name+".npz"),qpos=qposes,qvel=qvels,body_poses=body_poses,
        body_names=np.array([r["name"] for r in report["free_bodies"]]),all_body_poses=all_body_poses,
        all_body_names=np.array([mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,index) for index in range(model.nbody)]),
        mocap_pos=mocap_positions,mocap_quat=mocap_quaternions,timestamps=np.arange(count)/report["fps"])
    metrics=[]
    for index,record in enumerate(report["free_bodies"]):
        poses=body_poses[:,index]
        metrics.append({**record,"max_lift_m":float(np.max(poses[:,2]-poses[0,2])),
            "final_displacement_m":float(np.linalg.norm(poses[-1,:3]-poses[0,:3])),
            "initial_position":poses[0,:3].tolist(),"final_position":poses[-1,:3].tolist(),
            "final_speed_m_s":float(np.linalg.norm(qvels[-1,model.jnt_dofadr[free_joints[index]]:model.jnt_dofadr[free_joints[index]]+3])),
            "contact_samples":per_body_contacts[free_ids[index]]})
    result={"task":report["task"],"engine":"MuJoCo "+mujoco.__version__,"frames":count,"fps":report["fps"],
        "complete_episode":count==report["frames"],"open_gripper_ablation":open_gripper,"finite_state_checks_passed":True,
        "gravity_probe":gravity,"maximum_penetration_m":max_penetration,"maximum_abs_generalized_speed":max_speed,
        "settling_maximum_penetration_m":settle_penetration,"maximum_penetration_event":penetration_event,
        "input_sha256":{name:hashlib.sha256((directory/name).read_bytes()).hexdigest() for name in ("model.xml","controls.npz")},
        "motor_maximum_force":max_force.tolist(),"motor_force_limits":model.actuator_forcerange.tolist(),
        "force_limits_respected":bool(np.all(max_force<=model.actuator_forcerange[:,1]+1e-6)),
        "initial_settle_shift_m":settle_shift,"body_metrics":metrics,"seconds_to_simulate":time.monotonic()-start,
        "no_free_body_pose_resets_after_initialization":True,"free_body_animation_controls":False,
        "task_success_certified":False,"limitations":report["limitations"]}
    (directory/(output_name+"_report.json")).write_text(json.dumps(result,indent=2))
    (directory/(output_name+"_contacts.json")).write_text(json.dumps(contact_frames))
    print("DYNAMICS_COMPLETE",report["task"],count,"frames",round(result["seconds_to_simulate"],1),"seconds",flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--task-dir",type=Path,required=True)
    parser.add_argument("--frames",type=int)
    parser.add_argument("--open-gripper",action="store_true")
    args=parser.parse_args()
    simulate(args.task_dir,args.frames,args.open_gripper)
