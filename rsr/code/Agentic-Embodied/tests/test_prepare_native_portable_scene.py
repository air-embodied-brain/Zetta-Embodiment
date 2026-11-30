import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/deployment/prepare_native_portable_scene.py'
SPEC = importlib.util.spec_from_file_location('prepare_native_portable_scene', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
PROFILE_SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/deployment/prepare_pi05_lift_profile.py'
PROFILE_SPEC = importlib.util.spec_from_file_location('prepare_pi05_lift_profile', PROFILE_SCRIPT)
PROFILE_MODULE = importlib.util.module_from_spec(PROFILE_SPEC)
PROFILE_SPEC.loader.exec_module(PROFILE_MODULE)


def test_unsupported_evaluator_becomes_unscored_with_provenance():
    criterion = {
        'evaluator': 'both_pens_supported_inside_hollow_rack_after_correctly_timed_contact_lift',
        'parameters': {'contact': 'precise'},
    }
    success, report = MODULE.adapt_success_criterion({'success': criterion}, {}, {})

    assert success == {'evaluator': 'unscored', 'parameters': {}}
    assert report['status'] == 'unsupported_unscored'
    assert report['reason'] == 'unsupported_evaluator'
    assert report['source_evaluator'] == criterion['evaluator']
    assert report['source_criterion'] == criterion


def test_particle_fluid_payload_is_validated_and_preserved(tmp_path):
    import json
    import numpy as np

    member = 'fluid/water_reset.npz'
    path = tmp_path / member
    path.parent.mkdir()
    np.savez(path, positions=np.zeros((2, 3), dtype=np.float32),
             velocities=np.ones((2, 3), dtype=np.float32))
    entry = {'system_prim': '/World/WaterSystem', 'particles_prim': '/World/Water',
             'reset_file': member}
    assert MODULE.validate_particle_fluids(tmp_path, {'particle_fluids': [entry]}) == [entry]
    path.write_bytes(b'not an npz')
    try:
        MODULE.validate_particle_fluids(tmp_path, {'particle_fluids': [entry]})
    except ValueError as exc:
        assert 'invalid particle fluid reset payload' in str(exc)
    else:
        raise AssertionError('invalid fluid reset payload must fail')


def test_room_contract_does_not_gate_on_capability_labels(tmp_path):
    import json

    roles = {'schema_version': 'arx.scene_roles.v1', 'physics_scene': '/PhysicsScene',
             'roles': {name: [f'/{name}'] for name in
                       ('robot', 'task', 'supports', 'background', 'lighting')}}
    adaptation = {'schema_version': 'arx.scene_adaptation.v1',
                  'lift_change': {'already_applied': True, 'delta_m': .4,
                                  'reset_position_m': .6}}
    (tmp_path / 'scene_roles.json').write_text(json.dumps(roles))
    (tmp_path / 'scene_adaptation.json').write_text(json.dumps(adaptation))
    metadata = {'schema_version': MODULE.ROOM_SCHEMA,
                'required_capabilities': ['particle_fluids.v1', 'auxiliary_constraints.v1']}
    isaac = {'reset_pose_frame': 'world', 'initial_robot_pose': {'position': [0, 0, 0]},
             'initial_joint_positions': {'joint_lift': .6}}
    result = MODULE.validate_room_contract(tmp_path, metadata, isaac)
    assert result['roles'] == roles


def test_v1_and_v2_entrypoints_pin_different_schemas():
    import importlib.util

    v2_path = SCRIPT.with_name('prepare_native_portable_scene_v2.py')
    spec = importlib.util.spec_from_file_location('prepare_native_portable_scene_v2', v2_path)
    v2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v2)
    assert MODULE.EXPECTED_SCHEMA == MODULE.SCHEMA
    assert v2._converter.EXPECTED_SCHEMA == MODULE.ROOM_SCHEMA


def test_portable_mapping_is_normalized_to_policy_channels():
    stage = {name: name for name in (
        [f'left_arm_joint{i}' for i in range(1, 7)]
        + ['left_catch_joint1', 'left_catch_joint2']
        + [f'right_arm_joint{i}' for i in range(1, 7)]
        + ['right_catch_joint1', 'right_catch_joint2'])}
    runtime, provenance = MODULE.adapt_mapping({
        'schema_version': MODULE.SCHEMA, 'native_to_stage_joint': stage,
        'gripper': {'maximum_per_catch_travel_m': 0.0445}, 'link_prims': {}})
    assert len(runtime['joint_names']) == 14
    assert runtime['joint_names'][6] == ['left_catch_joint1', 'left_catch_joint2']
    assert runtime['joint_names'][13] == ['right_catch_joint1', 'right_catch_joint2']
    assert runtime['finger_position_ranges'] == [[0.0, 0.0445], [0.0, 0.0445]]
    assert provenance['link_prims'] == {}


def test_supported_evaluator_missing_bindings_becomes_unscored():
    success, report = MODULE.adapt_success_criterion(
        {'success': {'evaluator': 'articulation_joint_and_support_v1'}}, {}, {})

    assert success['evaluator'] == 'unscored'
    assert report['reason'] == 'missing_articulation_target_or_support_binding'


def test_water_progress_evaluator_is_preserved_by_portable_adapter():
    criterion = {'evaluator': 'water_pour_progress_v1', 'parameters': {
        'kettle_prim': '/World/Bodies/kettle', 'cup_prim': '/World/Bodies/cup_red',
        'particles_prim': '/World/Water', 'kettle_lift_m': 0.05,
        'fluid_fraction_in_cup': 2 / 3, 'cup_upright_tolerance_deg': 10,
        'cup_lift_m': 0.05, 'cup_inside_floor_z_m': 0.0,
        'cup_inside_wall_z_m': 0.003, 'cup_inside_rim_z_m': 0.10654,
        'cup_inside_floor_radius_m': 0.0253123,
        'cup_inside_wall_radius_m': 0.0223123,
        'cup_inside_rim_radius_m': 0.035942,
    }}
    success, report = MODULE.adapt_success_criterion({'success': criterion}, {}, {})

    assert success == criterion
    assert report == {'status': 'adapted', 'source_evaluator': 'water_pour_progress_v1'}


def test_pen_rack_progress_evaluator_migrates_with_matching_bindings():
    criterion = {'evaluator': 'pen_rack_progress_v1', 'parameters': {
        'pen_prim': '/World/Bodies/pen', 'rack_prim': '/World/Bodies/pen_rack',
        'lift_height_m': 0.05, 'min_rack_contact_points': 2,
        'still_seconds': 1.0, 'max_linear_speed_m_s': 0.01,
        'max_angular_speed_rad_s': 0.1,
    }}
    raw_isaac = {'target_prims': {'pen': '/World/Bodies/pen',
                                  'pen_rack': '/World/Bodies/pen_rack'}}
    success, report = MODULE.adapt_success_criterion(
        {'success_evaluation': criterion}, raw_isaac, {})

    assert success['evaluator'] == 'pen_tall_cup_progress_v2'
    assert success['parameters']['lift_height_m'] == .05
    assert 'min_rack_contact_points' not in success['parameters']
    assert report == {'status': 'adapted', 'source_evaluator': 'pen_rack_progress_v1'}


def test_auxiliary_state_comes_from_declared_joint_reset(tmp_path):
    import json

    (tmp_path / 'isaacsim.json').write_text(json.dumps({
        'initial_joint_positions': {
            'joint_h_1': -0.2, 'joint_h_2': 0.6,
            'joint_wheel1': 3.0,
        }, 'fixed_joint_positions': {'joint_lift': 0.17}}))
    (tmp_path / 'articulation.json').write_text(json.dumps({
        'auxiliary_robot_joints': ['joint_wheel1', 'joint_lift', 'joint_h_1', 'joint_h_2']}))
    profile = {'joint_conventions': {'lift_sdk_to_m': 0.01}}

    assert PROFILE_MODULE.auxiliary_state(tmp_path, profile) == [-0.2, 0.6, 17.0]


def test_auxiliary_state_rejects_missing_declared_reset(tmp_path):
    import json

    (tmp_path / 'isaacsim.json').write_text(json.dumps({'initial_joint_positions': {}}))
    (tmp_path / 'articulation.json').write_text(json.dumps({
        'auxiliary_robot_joints': ['joint_h_1']}))
    try:
        PROFILE_MODULE.auxiliary_state(tmp_path, {'joint_conventions': {'lift_sdk_to_m': 0.01}})
    except ValueError as exc:
        assert 'lack reset positions' in str(exc)
    else:
        raise AssertionError('missing reset must fail')


def test_auxiliary_state_preserves_structurally_fixed_head(tmp_path):
    import json

    (tmp_path / 'isaacsim.json').write_text(json.dumps({
        'initial_joint_positions': {'joint_wheel1': 0.},
        'fixed_joint_positions': {'joint_lift': .17, 'joint_h_1': -.2, 'joint_h_2': .6}}))
    (tmp_path / 'articulation.json').write_text(json.dumps({
        'auxiliary_robot_joints': ['joint_wheel1', 'joint_lift', 'joint_h_1', 'joint_h_2']}))
    assert PROFILE_MODULE.auxiliary_state(
        tmp_path, {'joint_conventions': {'lift_sdk_to_m': .01}}) == [-.2, .6, 17.]
