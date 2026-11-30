#!/usr/bin/env python3
"""Prepare one autonomous LIFT pen episode from the portable replay delivery."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET
import zipfile

import mujoco
import numpy as np


def prepare(archive, calibration, output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    source=output/'source';source.mkdir()
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if not (source/name).resolve().is_relative_to(source.resolve()):raise ValueError('unsafe ZIP path')
        z.extractall(source)
    for line in (source/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split(maxsplit=1);name=name.lstrip('*')
        if hashlib.sha256((source/name).read_bytes()).hexdigest()!=digest:raise ValueError(f'archive checksum: {name}')
    bundle=output/'episode_000000';bundle.mkdir()
    for name in ('assets','robot'):shutil.copytree(source/name,bundle/name)
    cal=json.loads(Path(calibration).read_text());tr=np.load(source/'trajectory.npz')
    root=ET.parse(source/'model.xml').getroot()
    # A closed-loop controller needs actual drives, not replay qpos overwrite.
    root.find('option').set('timestep',str(1/600))
    names=[f'left_joint{i}' for i in range(1,7)]+[f'right_joint{i}' for i in range(11,17)]
    fingers=['left_joint7','left_joint8','right_joint17','right_joint18']
    vals=dict(zip(names,tr['qpos'][0]))
    vals.update(dict(zip(fingers,np.repeat(np.clip(tr['gripper_sdk'][0],0,5)*.022/5,2))))
    bodyvals={'joint_lift':float(tr['body_height_sdk'][0]*.01),
              'joint_h_1':float(tr['head_yaw'][0]),'joint_h_2':float(tr['head_pitch'][0])}
    joints={j.get('name'):j for j in root.iter('joint')}
    for name,v in bodyvals.items():
        # Preserve the exact initial transform while making these axes fixed.
        body=next(b for b in root.iter('body') if joints[name] in list(b))
        axis=np.fromstring(joints[name].get('axis'),sep=' ');axis/=np.linalg.norm(axis)
        if joints[name].get('type')=='slide':
            p=np.fromstring(body.get('pos','0 0 0'),sep=' ')
            from scipy.spatial.transform import Rotation
            q=np.fromstring(body.get('quat','1 0 0 0'),sep=' ')
            p+=Rotation.from_quat(q[[1,2,3,0]]).apply(axis*v);body.set('pos',' '.join(map(str,p)))
        else:
            from scipy.spatial.transform import Rotation
            q=np.fromstring(body.get('quat','1 0 0 0'),sep=' ')
            q=(Rotation.from_quat(q[[1,2,3,0]])*Rotation.from_rotvec(axis*v)).as_quat()
            body.set('quat',' '.join(map(str,q[[3,0,1,2]])))
        body.remove(joints[name])
    for name in fingers[::2]:
        j=joints[name];axis=-np.fromstring(j.get('axis'),sep=' ')
        j.set('axis',' '.join(map(str,axis)));j.set('range','0 .022')
    for name in fingers[1::2]:joints[name].set('range','0 .022')
    act=root.find('actuator');act.clear()
    for name in names:
        j=joints[name];axis=np.fromstring(j.get('axis'),sep=' ');axis/=np.linalg.norm(axis)
        j.set('axis',' '.join(map(str,axis)));j.set('limited','true');j.set('range','-3.141592653589793 3.141592653589793');j.set('damping','2')
        ET.SubElement(act,'position',name=name+'_motor',joint=name,kp='400',kv='40',forcerange='-100 100')
    for name in fingers:
        ET.SubElement(act,'position',name=name+'_motor',joint=name,kp='6000',kv='70',ctrlrange='0 .022',forcerange='-40 40')
    for b in root.iter('body'):
        if b.get('name','').startswith(('left_','right_')):b.set('gravcomp','1')
    for cam in root.iter('camera'):cam.set('name',cam.get('name')+'_rgb')
    for k in root.findall('keyframe'):root.remove(k)
    xml=bundle/'scene.xml';ET.ElementTree(root).write(xml)
    m=mujoco.MjModel.from_xml_path(str(xml));d=mujoco.MjData(m)
    for name,v in vals.items():d.qpos[m.joint(name).qposadr[0]]=v
    for i in range(m.nu):d.ctrl[i]=d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]]
    mujoco.mj_forward(m,d)
    key=ET.SubElement(ET.SubElement(root,'keyframe'),'key',name='initial')
    for name,v in (('qpos',d.qpos),('qvel',d.qvel),('ctrl',d.ctrl)):key.set(name,' '.join(map(str,v)))
    ET.ElementTree(root).write(xml);m=mujoco.MjModel.from_xml_path(str(xml));mujoco.mj_saveModel(m,str(bundle/'model.mjb'))
    np.savez(bundle/'reset_state.npz',qpos=d.qpos,qvel=d.qvel,time=0.)
    channels=names[:6]+[fingers[:2]]+names[6:]+[fingers[2:]]
    mapping=dict(schema_version=2,joint_names=channels,actuator_names=[[n+'_motor' for n in c] if isinstance(c,list) else c+'_motor' for c in channels],finger_position_ranges=[[0,.022]]*2)
    task=json.loads(Path('robots/arx/manifests/pickup_test_tube.yaml').read_text())
    task.update(name='put_pen_in_box',display_name='PutPenInBox',instruction='Pick up the pen and place it in the pen box.')
    task['start_state']=[*tr['qpos'][0,:6],-3.4*min(5,tr['gripper_sdk'][0,0])/5,*tr['qpos'][0,6:],-3.4*min(5,tr['gripper_sdk'][0,1])/5]
    task['control'].update(lock_left_arm=False,zero_left_model_state=False,gripper_command_offsets=[0,0])
    task['starting_scenes']=dict(selection='explicit',default_scene_id='pen_episode002',allowed_scene_ids=['pen_episode002'])
    task['success']=dict(evaluator='pen_scene_unscored_v1',parameters=dict(target_logical_id='pen_on_book',allowed_gripper='right',lift_height_m=.01,hold_steps=5,require_bilateral_finger_contact=True))
    target=next(b.get('name') for b in root.iter('body') if 'on_book' in b.get('name','').lower())
    meta=dict(schema_version='zetta_prepared_scene_v1',scene_id='pen_episode002',task_name='put_pen_in_box',preserve_physics_timestep=True,render_geom_groups=[0,1,2],logical_body_map=dict(pen_on_book=target,right_finger_a='right_link17',right_finger_b='right_link18'),robot='LIFT',body_sdk=[float(tr['head_yaw'][0]),float(tr['head_pitch'][0]),float(tr['body_height_sdk'][0])],task_success_scored=False)
    for name,value in [('mapping.json',mapping),('task.yaml',task),('metadata.json',meta),('lift_calibration.json',cal)]:
        (bundle/name).write_text(json.dumps(value,indent=2)+'\n')
    shutil.copy2(bundle/'robot/urdf/acone.urdf',bundle/'acone.urdf')
    print(bundle)
    return bundle


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,default=Path('portable_scene.zip'));p.add_argument('--calibration',type=Path,default=Path('/opt/zetta-rsr/code/astra-real2sim-refinement/robot/pen_lift_scene_calibration.json'));p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();prepare(a.archive,a.calibration,a.output)
