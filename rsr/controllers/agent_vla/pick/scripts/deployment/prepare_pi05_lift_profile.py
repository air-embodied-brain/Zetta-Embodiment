#!/usr/bin/env python3
"""Bind Pi0.5 SDK FK and confirmed joint conventions to a whole-LIFT scene."""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from scipy.spatial.transform import Rotation

from robots.arx.gateway.policy import Pi05Contract
from robots.arx.pi05.execution import ExecutionConfig, sha256

PROFILE_DIR=Path(__file__).resolve().parents[2]/'robots/arx/pi05/profiles/lift_camera_baseline_v1'

def auxiliary_state(bundle, robot_profile):
    """Derive policy head/lift state from portable reset data, not metadata aliases."""
    isaac = json.loads((bundle/'isaacsim.json').read_text())
    articulation = json.loads((bundle/'articulation.json').read_text())
    reset = isaac.get('initial_joint_positions', {})
    fixed = isaac.get('fixed_joint_positions', {})
    names = articulation.get('auxiliary_robot_joints', articulation.get('non_robot_joints', []))
    if not isinstance(names, list):
        raise ValueError('articulation auxiliary_robot_joints must be a list')
    # Native adaptation welds the lift and head at captured reset coordinates,
    # moving those values from initial_joint_positions to fixed_joint_positions.
    positions = {name: reset[name] if name in reset else fixed[name]
                 for name in names if name in reset or name in fixed}
    missing = [name for name in names if name not in positions]
    if missing:
        raise ValueError(f'auxiliary joints lack reset positions: {missing}')
    if any(not np.isfinite(float(positions[name])) for name in names):
        raise ValueError('auxiliary joint reset positions must be finite')
    # The portable LIFT v1 profile maps h_1/h_2 to head yaw/pitch and
    # joint_lift metres to SDK height units. Unrelated wheel DOFs are ignored.
    by_name = {name: float(positions[name]) for name in names}
    head_yaw = by_name.get('joint_h_1', 0.0)
    head_pitch = by_name.get('joint_h_2', 0.0)
    lift = by_name.get('joint_lift', 0.0) / float(
        robot_profile['joint_conventions']['lift_sdk_to_m'])
    return [head_yaw, head_pitch, lift]


def write_profile(bundle, alignment, robot_profile_path, model_profile_path, max_joint_step_rad=None):
    bundle=Path(bundle);cal=json.loads((bundle/'lift_calibration.json').read_text())
    mapping=json.loads((bundle/'mapping.json').read_text())
    robot_profile=json.loads(Path(robot_profile_path).read_text())
    model_profile=json.loads(Path(model_profile_path).read_text())
    if max_joint_step_rad is None:
        max_joint_step_rad=robot_profile['execution']['per_sample_joint_step_guard']
    alignment=Path(alignment)
    if sha256(alignment)!=robot_profile['repository_inputs']['alignment_archive_sha256']:
        raise ValueError('alignment archive does not match robot profile')
    urdf_path=bundle/robot_profile['archive_inputs']['urdf']
    urdf=ET.parse(urdf_path).getroot()
    urdf_joints={j.get('name'):j for j in urdf.findall('joint')}
    evidence=bundle/'calibration_evidence';evidence.mkdir(exist_ok=True)
    with zipfile.ZipFile(alignment) as z:
        prefix='pi05-simulation-alignment/'
        files=json.loads(z.read(prefix+'PACKAGE_SHA256.json'))
        for name,v in files.items():
            data=z.read(prefix+name)
            if hashlib.sha256(data).hexdigest()!=v['sha256']:raise ValueError('alignment checksum '+name)
        for name in ('README.txt','joint_eef_pairs.json','fk_validation.json','body_constants_sdk.json','sdk/R5/py/ARX_R5_python/bimanual/script/X5liteaa0.urdf'):
            (evidence/Path(name).name).write_bytes(z.read(prefix+name))
    root=ET.parse(evidence/'X5liteaa0.urdf').getroot();sdk_links=[]
    zero=np.eye(4)
    for i in range(1,7):
        j=root.find(f"joint[@name='joint{i}']");o=j.find('origin');r=Rotation.from_euler('xyz',np.fromstring(o.get('rpy'),sep=' '));q=r.as_quat()
        p=np.fromstring(o.get('xyz'),sep=' ');axis=np.fromstring(j.find('axis').get('xyz'),sep=' ');axis/=np.linalg.norm(axis)
        sdk_links.append(dict(position=p.tolist(),quaternion=q[[3,0,1,2]].tolist(),axis=axis.tolist(),limits=[-np.pi,np.pi]))
        t=np.eye(4);t[:3,:3]=r.as_matrix();t[:3,3]=p;zero=zero@t
    # SDK pose origin is link6 at zero joints, not mechanical base_link.
    sdk=dict(base_position=(-zero[:3,3]).tolist(),base_quaternion=[1,0,0,0],links=sdk_links,tcp_offset=[0,0,0])
    arms={};channels=[]
    identity=dict(position=[0,0,0],quaternion_wxyz=[1,0,0,0])
    catch=float(robot_profile['joint_conventions']['maximum_per_catch_travel_m'])
    total=float(robot_profile['joint_conventions']['maximum_total_opening_m'])
    gripper=dict(scale=-5/3.4,offset=0,
        command_limits=robot_profile['joint_conventions']['gripper_command_limits'],
        sdk_action_limits=robot_profile['joint_conventions']['gripper_sdk_action_limits'])
    for side,offset in [('left',0),('right',7)]:
        links=[]
        for channel in mapping['joint_names'][offset:offset+6]:
            name=channel[0] if isinstance(channel,list) else channel
            j=urdf_joints.get(name)
            if j is None or j.get('type') not in {'continuous','revolute'}:
                raise ValueError(f'URDF is missing revolute joint {name}')
            origin=j.find('origin');axis=j.find('axis')
            if origin is None or axis is None: raise ValueError(f'URDF joint {name} lacks origin or axis')
            position=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
            euler=np.fromstring(origin.get('rpy','0 0 0'),sep=' ')
            q=Rotation.from_euler('xyz',euler).as_quat()[[3,0,1,2]]
            direction=np.fromstring(axis.get('xyz','0 0 1'),sep=' ')
            direction=direction/np.linalg.norm(direction)
            limit=j.find('limit')
            bounds=([-np.pi,np.pi] if j.get('type')=='continuous' else
                    [float(limit.get('lower')),float(limit.get('upper'))])
            links.append(dict(position=position.tolist(),quaternion=q.tolist(),axis=direction.tolist(),limits=bounds))
        native=dict(base_position=[0,0,0],base_quaternion=[1,0,0,0],links=links,tcp_offset=[0,0,0])
        arms[side]=dict(kinematics=native,sdk_kinematics=sdk,control_from_training=identity,training_tcp_from_control_tcp=identity,gripper=gripper,max_joint_step_rad=max_joint_step_rad)
        signs=(robot_profile['joint_conventions']['left_signs'] if side=='left'
               else cal['robot']['motion_conversion']['right_signs'])
        channels.extend([dict(scale=s,offset=0,command_limits=[-np.pi,np.pi]) for s in signs]+[gripper])
    evidence_hashes={str(p.relative_to(bundle)):sha256(p) for p in evidence.iterdir()}
    evidence_hashes['lift_calibration.json']=sha256(bundle/'lift_calibration.json')
    profile='lift-sdk-joints-'+sha256(bundle/'lift_calibration.json')[:12]
    right_signs=cal['robot']['motion_conversion']['right_signs']
    config=ExecutionConfig.model_validate(dict(schema_version='arx.pi05.execution.v1',mode='provisional_simulation',assumptions=[
        'Whole LIFT native placements and camera calibration come from the bundled robot profile.',
        'SDK EEF solved in bundled SDK FK then retargeted via user-confirmed joint signs, not equated to LIFT flange world pose.',
        f'Right signs {right_signs}, left unchanged; zero offsets; applied exactly once.',
        f'Gripper maximum total opening is {total:.4f} m and per-catch travel is {catch:.4f} m; episode reset is read from the archive. Saturate SDK actions to [0,5]; raw outputs logged.',
        f"Auxiliary head/lift state derives from isaacsim.json reset joints; lift metres convert by SDK-to-metre scale {robot_profile['joint_conventions']['lift_sdk_to_m']}.",
        (f'Experimental profile limits each sample to {max_joint_step_rad} rad; this does not validate spatial/TCP correspondence.'
         if max_joint_step_rad is not None else
         'Per-sample joint step guard is disabled; this does not validate spatial/TCP correspondence.'),
        'Task success is unscored unless a separately validated task evaluator is supplied.'],
        scene_xml_sha256=sha256(bundle/'scene.xml'),mapping_sha256=sha256(bundle/'mapping.json'),task_sha256=sha256(bundle/'task.yaml'),
        simulator_files_sha256={**{n:sha256(bundle/n) for n in ('metadata.json','model.mjb','reset_state.npz','scene.usd','isaacsim.json') if (bundle/n).exists()},**evidence_hashes},
        calibration=dict(schema_version='arx.pi05.control.v1',calibration_id=profile,state_profile=profile,evidence='calibration_evidence/README.txt; lift_calibration.json; SDK FK paired samples; supplied LIFT joint signs; spatial correspondence unresolved',**arms,state_channels=channels),auxiliary_sdk=auxiliary_state(bundle, robot_profile)))
    out=bundle/'pi05_execution.json';out.write_text(config.model_dump_json(indent=2)+'\n')
    contract=Pi05Contract(schema_version='arx.pi05.backend.v1',camera_sources=model_profile['camera_sources'],state_profile=profile,execution_config=out.name,execution_config_sha256=sha256(out),norm_stats_sha256=model_profile['norm_stats_sha256'],params_metadata_sha256=model_profile['params_metadata_sha256'],tokenizer_sha256=model_profile['tokenizer_sha256'],action_horizon=model_profile['action_horizon'],state_dim=model_profile['state_dim'],action_dim=model_profile['action_dim'],action_hz=model_profile['action_hz'],action_semantic=model_profile['action_semantic'])
    payload={**contract.__dict__, 'model': model_profile['model'],
             'rtc_enabled': model_profile.get('rtc_enabled', False),
             'rtc_training_max_delay': model_profile.get('rtc_training_max_delay', 0)}
    (bundle/'pi05_backend.json').write_text(json.dumps(payload,indent=2)+'\n')
    print(bundle/'pi05_backend.json')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,required=True);p.add_argument('--alignment',type=Path,default=Path('pi05-simulation-alignment.zip'));p.add_argument('--robot-profile',type=Path,default=PROFILE_DIR/'robot_profile.json');p.add_argument('--model-profile',type=Path,default=PROFILE_DIR/'model_profile.json');p.add_argument('--max-joint-step-rad',default=None,help="positive radians, or 'none' to disable the per-sample guard");a=p.parse_args();guard=(None if str(a.max_joint_step_rad).lower() in {'none','null','off'} else float(a.max_joint_step_rad)) if a.max_joint_step_rad is not None else None;write_profile(a.bundle,a.alignment,a.robot_profile,a.model_profile,guard)
