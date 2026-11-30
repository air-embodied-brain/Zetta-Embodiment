#!/usr/bin/env python3
"""Create explicitly provisional, scene-bound Pi0.5 simulator configuration."""
import argparse
import json
from pathlib import Path

from robots.arx.gateway.policy import Pi05Contract
from robots.arx.pi05.execution import ExecutionConfig, sha256

BODY_PRESETS = {
    'CloseLaptop-A': (-0.000572204590, 0.299267768860, 19.024757385),
    'CloseLaptop-B': (-0.003623962402, 0.628605455160, 18.917562485),
    'PutPenInBox': (-0.003242492676, 0.666247367859, 17.731555939),
    'CloseBook': (-0.003242492676, 0.673876762390, 12.109124184),
}


def prepare(scene, output, auxiliary=(0., 0., 0.), body_preset='PutPenInBox',
            apply_sdk_reference=False):
    scene = Path(scene).resolve(strict=True)
    output = Path(output)
    if output.exists():
        raise ValueError('output must be a new directory')
    derived = json.loads((scene/'pi05_scene_derivation.json').read_text())
    sdk_reference_in_base = dict(position=[0.0977, 0.000049559215386252146,
                                           0.16350000036570142],
                                 quaternion_wxyz=[1., 0., 0., 0.])
    identity = dict(position=[0., 0., 0.], quaternion_wxyz=[1., 0., 0., 0.])
    if auxiliary is None:
        if body_preset not in BODY_PRESETS:
            raise ValueError(f'unknown body preset {body_preset!r}')
        auxiliary = BODY_PRESETS[body_preset]
    gripper = dict(scale=-5./3.4, offset=0., command_limits=[-3.4, 0.],
                   sdk_action_limits=[0., 5.])
    arms, channels = {}, []
    for side in ('left', 'right'):
        links = [dict(position=link['position'], quaternion=link['quaternion'],
                      axis=link['axis'], limits=[max(-3.141592653589793, link['limits'][0]),
                                               min(3.141592653589793, link['limits'][1])])
                 for link in derived['arms'][side]['links']]
        # Common joint-limit intersection supported by MuJoCo and native PhysX.
        arms[side] = dict(kinematics=dict(base_position=[0., 0., 0.],
            base_quaternion=[1., 0., 0., 0.], links=links, tcp_offset=[0., 0., 0.]),
            control_from_training=sdk_reference_in_base if apply_sdk_reference else identity,
            training_tcp_from_control_tcp=identity,
            gripper=gripper, max_joint_step_rad=.035*15/20)
        channels.extend([dict(scale=1., offset=0., command_limits=link['limits']) for link in links]+[gripper])
    profile = 'provisional-sdk-link6-'+sha256(scene/'scene.xml')[:12]
    config = ExecutionConfig.model_validate(dict(schema_version='arx.pi05.execution.v1',
        mode='provisional_simulation', assumptions=[
            'SDK joint order/sign/zero equal scene J1-J6, radians.',
            ('SDK arm base uses the supplied R5 reference-origin translation into the simulator base.'
             if apply_sdk_reference else 'SDK arm base is provisionally identical to the simulator base.'),
            'SDK EEF is link6; the supplied SDK reference-origin translation is applied.',
            'SDK gripper 0=closed, 5=open, linear over 44 mm per finger.',
            f'Head yaw/pitch/lift are fixed SDK values {list(auxiliary)}; no measured correspondence.',
            'Scene front/left/right cameras approximate head/left-wrist/right-wrist training views.'],
        scene_xml_sha256=sha256(scene/'scene.xml'), mapping_sha256=sha256(scene/'mapping.json'),
        task_sha256=sha256(scene/'task.yaml'),
        simulator_files_sha256={name:sha256(scene/name) for name in
            ('metadata.json','model.mjb','reset_state.npz','isaacsim.json','scene.usd') if (scene/name).is_file()},
        calibration=dict(schema_version='arx.pi05.control.v1', calibration_id=profile,
            state_profile=profile, evidence='Scene-derived geometry; unverified SDK assumptions listed in execution configuration.',
            **arms, state_channels=channels), auxiliary_sdk=list(auxiliary)))
    output.mkdir(parents=True)
    (output/'execution.json').write_text(config.model_dump_json(indent=2)+'\n')
    contract = Pi05Contract(schema_version='arx.pi05.backend.v1',
        camera_sources=dict(head='front_rgb', left_wrist='left_rgb', right_wrist='right_rgb'),
        state_profile=profile, execution_config='execution.json',
        execution_config_sha256=sha256(output/'execution.json'),
        norm_stats_sha256='e7b80834caba0e6aec456de71e9f683c05077f8d0c6b2d287c9f743351cd1bb4',
        params_metadata_sha256='303a4e354814928e1d29b75e310f2c1ac7e7e29b62f48395b631045ca1cffc73',
        tokenizer_sha256='8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6')
    (output/'backend.json').write_text(json.dumps(contract.__dict__,indent=2)+'\n')
    return output/'backend.json'


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--auxiliary-sdk', type=float, nargs=3, default=None,
                   metavar=('HEAD_YAW','HEAD_PITCH','LIFT'))
    p.add_argument('--body-preset', choices=tuple(BODY_PRESETS), default='PutPenInBox')
    a=p.parse_args()
    print(prepare(a.scene,a.output,a.auxiliary_sdk,a.body_preset,apply_sdk_reference=True))
