#!/usr/bin/env python3
"""Offline PickUp contact selection and threshold rollout characterization (metres)."""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import mujoco
import numpy as np


def vector(value):
    value = np.asarray(value, dtype=float)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError("Expected a finite XYZ vector")
    return value


def rotation(quaternion):
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError("Expected a nonzero finite wxyz quaternion")
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, q / np.linalg.norm(q))
    return matrix.reshape(3, 3)


def normalized_quaternion(quaternion):
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError("Expected a nonzero finite wxyz quaternion")
    return q / np.linalg.norm(q)


def multiply_quaternions(left, right):
    aw, ax, ay, az = normalized_quaternion(left)
    bw, bx, by, bz = normalized_quaternion(right)
    return np.array([aw*bw-ax*bx-ay*by-az*bz,
                     aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx,
                     aw*bz+ax*by-ay*bx+az*bw])


def pose(value):
    if not isinstance(value, dict):
        raise ValueError("Expected a pose object")
    return vector(value.get("position_m")), normalized_quaternion(value.get("quaternion_wxyz"))


def compose_pose(parent, child):
    parent_p, parent_q = pose(parent)
    child_p, child_q = pose(child)
    return {"position_m": (parent_p + rotation(parent_q) @ child_p).tolist(),
            "quaternion_wxyz": multiply_quaternions(parent_q, child_q).tolist()}


def relative_pose(reference, world):
    ref_p, ref_q = pose(reference)
    world_p, world_q = pose(world)
    inverse = ref_q * np.array([1., -1., -1., -1.])
    return {"position_m": (rotation(ref_q).T @ (world_p-ref_p)).tolist(),
            "quaternion_wxyz": multiply_quaternions(inverse, world_q).tolist()}


def states(model, path):
    """Restore recorded states, never integrate or re-run the policy."""
    data = mujoco.MjData(model)
    with np.load(path, allow_pickle=False) as cache:
        if 'qpos' not in cache:
            raise ValueError('Full qpos states required; native Isaac caches need select_native_contact.py')
        qpos = cache['qpos']
        if qpos.ndim != 2 or qpos.shape[1] != model.nq or not np.isfinite(qpos).all():
            raise ValueError("qpos must be finite [frames, model.nq]")
        count = len(qpos)
        for key, shape in [('qvel', (count, model.nv)),
                           ('mocap_pos', (count, model.nmocap, 3)),
                           ('mocap_quat', (count, model.nmocap, 4))]:
            if key in cache and (cache[key].shape != shape or not np.isfinite(cache[key]).all()):
                raise ValueError(f"Invalid {key} shape or values; expected {shape}")
        if model.nmocap and not {'mocap_pos', 'mocap_quat'} <= set(cache.files):
            raise ValueError("Mocap model requires recorded mocap_pos and mocap_quat")
        times = cache['timestamps_s'] if 'timestamps_s' in cache else None
        if times is not None and (times.shape != (count,) or not np.isfinite(times).all()
                                  or np.any(np.diff(times) < 0)):
            raise ValueError("timestamps_s must be finite and chronological")
        for i in range(count):
            mujoco.mj_resetData(model, data)
            data.qpos[:] = qpos[i]
            for key in ('qvel', 'mocap_pos', 'mocap_quat'):
                if key in cache:
                    getattr(data, key)[:] = cache[key][i]
            mujoco.mj_forward(model, data)
            yield i, float(times[i]) if times is not None else None, data


def select_target(model, frames, target_body, finger_bodies):
    target_id = model.body(target_body).id
    fingers = {model.body(name).id for name in finger_bodies}
    if target_id in fingers or len(fingers) != 2:
        raise ValueError("Specify two distinct fingers and a distinct target body")
    for index, time, data in frames:
        for contact_index, contact in enumerate(data.contact):
            bodies = [int(model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2)]
            if contact.dist > 0 or not (target_id in bodies and any(b in fingers for b in bodies)):
                continue
            # MuJoCo reports the midpoint between the two contact surfaces.
            # normal points geom1 -> geom2; project to the target's surface.
            sign = -1 if bodies[0] == target_id else 1
            point = contact.pos + sign * 0.5 * contact.dist * contact.frame[:3]
            local = data.xmat[target_id].reshape(3, 3).T @ (point - data.xpos[target_id])
            return dict(schema_version='pickup.contact_target.v1', target_body=target_body,
                        finger_bodies=list(finger_bodies), target_local_position_m=local.tolist(),
                        target_local_pose={"position_m":local.tolist(),"quaternion_wxyz":[1.,0.,0.,0.]},
                        replay_frame_index=index, simulation_time_s=time,
                        contact_index=contact_index, contact_distance_m=float(contact.dist),
                        contact_world_position_m=point.tolist(),
                        selection='first nonpositive-distance contact; MuJoCo contact order breaks ties')
    raise ValueError("No target/finger contact found in recorded replay frames")


def pose_frames(model, path, target, fingers, lift):
    target_id = model.body(target).id
    finger_ids = [model.body(name).id for name in fingers]
    lift_id = model.joint(lift).id
    for index, time, data in states(model, path):
        yield dict(frame_index=index, simulation_time_s=time,
                   target_position_m=data.xpos[target_id].copy(),
                   target_quaternion_wxyz=data.xquat[target_id].copy(),
                   finger_positions_m=data.xpos[finger_ids].copy(),
                   lift_joint_position_m=data.xanchor[lift_id].copy())


def record_episode(frames, target, episode_id, success):
    if not isinstance(success, bool):
        raise ValueError("Episode outcome must be an explicit success/failure boolean")
    pending = [0.15, 0.125, 0.10, 0.075]
    records = []
    previous = -1
    for frame in frames:
        index = frame.get('step_index', frame.get('frame_index'))
        if not isinstance(index, int) or index <= previous:
            raise ValueError("frame_index must strictly increase")
        previous = index
        geometry = frame.get("geometry", frame)
        if "target_object_pose" in geometry and "gripper_pose" in geometry and "lift_joint_pose" in geometry:
            target_id = target.get("target_object_id", geometry.get("target_object_id"))
            task_objects = geometry.get("task_objects", {})
            if not target_id or target_id not in task_objects:
                raise ValueError("recorded geometry lacks the explicitly bound target object pose")
            base = task_objects[target_id]
            local_target = target.get("target_local_pose") or {
                "position_m": target["target_local_position_m"], "quaternion_wxyz": [1., 0., 0., 0.]}
            target_world = compose_pose(base, local_target)
            grasp_world = geometry["gripper_pose"]
            lift_world = geometry["lift_joint_pose"]
            if "frame_index" in frame and frame["frame_index"] != index:
                raise ValueError("geometry frame_index differs from step_index")
        elif all(key in frame for key in ("target_position_m", "target_quaternion_wxyz",
                                          "finger_positions_m", "lift_joint_position_m")):
            target_position = vector(frame["target_position_m"])
            target_quaternion = normalized_quaternion(frame["target_quaternion_wxyz"])
            ideal = target_position + rotation(target_quaternion) @ vector(target["target_local_position_m"])
            fingers = np.asarray(frame["finger_positions_m"], dtype=float)
            if fingers.shape != (2, 3) or not np.isfinite(fingers).all():
                raise ValueError("finger_positions_m must be finite [2,3]")
            grasp = fingers.mean(axis=0)
            lift = vector(frame["lift_joint_position_m"])
            delta = ideal-grasp
            distance = float(np.linalg.norm(delta))
            for threshold in pending[:]:
                if distance >= threshold:
                    continue
                records.append(dict(schema_version='pickup.rollout_threshold.v1', episode_id=episode_id,
                                    success=success, threshold_m=threshold,
                                    frame_kind='proximity_frame' if threshold == 0.15 else 'threshold_frame',
                                    frame_index=index, simulation_time_s=frame.get('simulation_time_s'),
                                    coordinate_axes='world', units='metres', distance_m=distance,
                                    target_body=target['target_body'],
                                    target_local_position_m=target['target_local_position_m'],
                                    ideal_target_world_position_m=ideal.tolist(), grasp_world_position_m=grasp.tolist(),
                                    lift_joint_world_position_m=lift.tolist(),
                                    ideal_target_relative_to_grasp_m=delta.tolist(),
                                    grasp_relative_to_lift_joint_m=(grasp-lift).tolist(),
                                    grasp_relative_to_ideal_target_m=(-delta).tolist()))
                pending.remove(threshold)
            continue
        else:
            raise ValueError("frame must provide recorded rollout geometry")
        target_in_lift = relative_pose(lift_world, target_world)
        gripper_in_lift = relative_pose(lift_world, grasp_world)
        gripper_in_target = relative_pose(target_world, grasp_world)
        distance = float(np.linalg.norm(vector(gripper_in_target["position_m"])))
        for threshold in pending[:]:
            if distance >= threshold:
                continue
            records.append(dict(schema_version='pickup.rollout_threshold.v1', episode_id=episode_id,
                                success=success, threshold_m=threshold,
                                frame_kind='proximity_frame' if threshold == 0.15 else 'threshold_frame',
                                frame_index=index, simulation_time_s=frame.get('simulation_time_s'),
                                units='metres', distance_m=distance,
                                target_body=target['target_body'],
                                target_pose_in_lift_joint=target_in_lift,
                                gripper_pose_in_lift_joint=gripper_in_lift,
                                gripper_pose_in_target=gripper_in_target))
            pending.remove(threshold)
    return records


def journal_frames(path):
    """Read immutable private world poses recorded alongside observations."""
    connection = sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            "SELECT payload FROM records WHERE kind='rollout_geometry' ORDER BY sequence"
        ).fetchall()
    finally:
        connection.close()
    frames = [json.loads(payload) for (payload,) in rows]
    if not frames:
        raise ValueError(f"no rollout_geometry records in {path}")
    if any("step_index" not in frame or "simulation_time_s" not in frame or "geometry" not in frame
           for frame in frames):
        raise ValueError(f"incomplete rollout_geometry event in {path}")
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    select = commands.add_parser('select-target')
    select.add_argument('--model', type=Path, required=True)
    select.add_argument('--states', type=Path, required=True)
    select.add_argument('--target-body', required=True)
    select.add_argument('--finger-bodies', nargs=2, required=True)
    select.add_argument('--output', type=Path, required=True)
    record = commands.add_parser('record')
    record.add_argument('--target', type=Path, required=True)
    record.add_argument('--episodes', type=Path, required=True, help='JSON list of episode specifications')
    record.add_argument('--output', type=Path, required=True)
    record.add_argument('--append', action='store_true')
    args = parser.parse_args()
    if args.command == 'select-target':
        model = mujoco.MjModel.from_xml_path(str(args.model.resolve()))
        target = select_target(model, states(model, args.states), args.target_body, args.finger_bodies)
        target['source_model'] = str(args.model.resolve())
        target['source_states'] = str(args.states.resolve())
        args.output.write_text(json.dumps(target, indent=2, allow_nan=False)+'\n')
        return
    target = json.loads(args.target.read_text())
    records = []
    for episode in json.loads(args.episodes.read_text()):
        def path(key):
            return (args.episodes.parent / episode[key]).resolve()
        if 'journal' in episode:
            frames = journal_frames(path('journal'))
        elif 'poses' in episode:
            with path('poses').open() as stream:
                frames = [json.loads(line) for line in stream if line.strip()]
        else:
            model = mujoco.MjModel.from_xml_path(str(path('model')))
            frames = pose_frames(model, path('states'), episode.get('target_body', target['target_body']),
                                 episode.get('finger_bodies', target['finger_bodies']), episode['lift_joint'])
        records.extend(record_episode(frames, target, episode['episode_id'], episode['success']))
    with args.output.open('a' if args.append else 'x') as stream:
        for record in records:
            stream.write(json.dumps(record, allow_nan=False)+'\n')
    print(json.dumps({'episodes': len(json.loads(args.episodes.read_text())), 'records': len(records)}))


if __name__ == '__main__':
    main()
