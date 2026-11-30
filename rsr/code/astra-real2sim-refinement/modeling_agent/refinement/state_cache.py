"""Reuse of verified trajectories for edits that cannot affect rigid-body dynamics."""
import copy,json
from pathlib import Path
import numpy as np
from .scene import digest

def dynamics_signature(scene):
    relevant=copy.deepcopy(scene)
    for name in ['lighting','cameras']:relevant.pop(name,None)
    for link in relevant['links']:link.pop('texture',None)
    return digest(relevant)

def reusable_from(scene,base_scene,evaluation_dir,protocol_hash):
    if dynamics_signature(scene)!=dynamics_signature(base_scene):return None
    report=json.loads((Path(evaluation_dir)/'evaluation.json').read_text())
    if report['protocol_hash']!=protocol_hash:raise ValueError('Cached physics must use the current protocol')
    return {'directory':str(Path(evaluation_dir).resolve()),'dynamics_signature':dynamics_signature(scene),'protocol_hash':protocol_hash}

def load_trajectory(spec,scene,sim,episode,initial):
    if spec['dynamics_signature']!=dynamics_signature(scene):raise ValueError('Physical scene changed: cache invalid')
    folder=Path(spec['directory'])/f"episode_{episode['index']:06d}"
    with np.load(folder/'rollout.npz') as z:rollout={k:z[k].copy() for k in z.files}
    if not np.array_equal(rollout['actions'],episode['action']) or not np.array_equal(rollout['time'],episode['time']) or not np.array_equal(rollout['state'],episode['state']):raise ValueError('Cached action/state/timestamp mismatch')
    if list(rollout['link_ids'])!=sim.names or rollout['qpos'].shape!=(episode['length'],sim.model.nq):raise ValueError('Cached topology mismatch')
    sim.reset(episode['state'][0],initial,episode_index=episode['index'])
    if not np.array_equal(sim.link_present,rollout['link_present']):raise ValueError('Cached episode presence mismatch')
    if not np.array_equal(sim.data.qpos,rollout['qpos'][0]):raise ValueError('Cached reset state differs')
    rollout['camera_position']=np.empty((episode['length'],sim.model.ncam,3));rollout['camera_rotation']=np.empty((episode['length'],sim.model.ncam,3,3));rollout['camera_fovy']=sim.model.cam_fovy.copy()
    physics=json.loads((folder/'physics.json').read_text());physics.update(replay_mode='cached_identical_dynamics',cached_from=str(folder),dynamics_signature=spec['dynamics_signature'])
    return rollout,physics
