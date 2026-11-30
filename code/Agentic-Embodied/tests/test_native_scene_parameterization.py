"""Pose invariants, declared constraints and sweep expansion (no inference)."""
import copy
import importlib.util
import json
from pathlib import Path
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]/'scripts/deployment'
sys.path.insert(0, str(SCRIPTS))
from parameterize_native_scene import (
    digest, edit_stage, read, validate_changes, validate_interface,
    validate_parameterized, write,
)
from run_native_scene_sweep import expand_grid


def interface():
    return {'schema_version': 'arx.scene_parameterization.v1',
            'task_relevant_objects': ['item'], 'objects': {
                'support': {'prim_paths': ['/World/support'], 'translate_axes': ['z'], 'rotate_axes': [],
                            'attached_objects': ['item', 'clutter']},
                'item': {'prim_paths': ['/World/item', '/World/lid'], 'translate_axes': ['x', 'y'],
                         'rotate_axes': ['z'], 'attached_objects': []},
                'clutter': {'prim_paths': ['/World/clutter'], 'translate_axes': [], 'rotate_axes': [],
                            'attached_objects': []}}}


def test_constraints():
    spec = interface()
    validate_changes(spec, {'support': {'translation_m': [0, 0, .03]}, 'item': {'rotation_deg': [0, 0, 10]}})
    with pytest.raises(ValueError, match='forbidden'):
        validate_changes(spec, {'item': {'translation_m': [0, 0, .03]}})
    with pytest.raises(ValueError, match='finite'):
        validate_changes(spec, {'item': {'translation_m': [float('nan'), 0, 0]}})
    spec['objects']['item']['attached_objects'] = ['support']
    with pytest.raises(ValueError, match='cycle'):
        validate_interface(spec)


def test_empty_parameterization_does_not_open_or_rewrite_usd(tmp_path):
    edit_stage(tmp_path, interface(), {})


def test_grid():
    grid = read(SCRIPTS.parents[1]/'configs/arx/parameterization/close_computer_grid.json')
    changes = expand_grid(grid)
    assert len(changes) == 9
    assert changes[0]['table']['translation_m'] == [0, 0, .03]
    assert changes[-1]['computer']['translation_m'] == [-.12, 0, 0]
    grid['grid'].append(copy.deepcopy(grid['grid'][0]))
    with pytest.raises(ValueError, match='duplicate'):
        expand_grid(grid)


def test_parameterized_candidate_can_resume_after_process_shutdown(tmp_path):
    root = tmp_path / 'candidate'
    bundle = root / 'episode_000000'
    bundle.mkdir(parents=True)
    for name in ('scene.usd', 'task.yaml', 'isaacsim.json', 'SHA256SUMS'):
        (bundle / name).write_text(name)
    base = tmp_path / 'base'
    changes = {'item': {'translation_m': [0.01, 0.0, 0.0]}}
    write(root / 'parameterization_applied.json', {
        'base': str(base.resolve()), 'changes': changes,
    })
    locked_files = {
        path.relative_to(root).as_posix(): digest(path)
        for path in root.rglob('*') if path.is_file()
    }
    write(root / 'execution.lock.json', {
        'schema_version': 'arx.native.parameterization_lock.v1',
        'files': locked_files,
    })
    write(root / 'PARAMETERIZED.json', {
        'status': 'parameterized',
        'execution_lock_sha256': digest(root / 'execution.lock.json'),
    })

    assert validate_parameterized(root, base=base, changes=changes)
    (root / 'PARAMETERIZED.json').unlink()
    write(root / 'READY.json', {
        'status': 'ready',
        'execution_lock_sha256': digest(root / 'execution.lock.json'),
    })
    assert validate_parameterized(root, base=base, changes=changes)
    assert not validate_parameterized(root, base=base, changes={'item': {}})
    (bundle / 'scene.usd').write_text('modified')
    assert not validate_parameterized(root, base=base, changes=changes)


def make_stage(tmp_path):
    pytest.importorskip('pxr.Usd')
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.CreateNew(str(tmp_path/'scene.usda'))
    UsdGeom.Xform.Define(stage, '/World')
    for name, pos in [('support', (0, 0, 1)), ('item', (.2, .1, 1.1)),
                      ('lid', (.2, .1, 1.2)), ('clutter', (.4, .2, 1.1)), ('robot', (2, 0, 0))]:
        xf = UsdGeom.Xform.Define(stage, '/World/'+name)
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
        UsdPhysics.MassAPI.Apply(xf.GetPrim()).CreateMassAttr(2)
    joint = UsdPhysics.RevoluteJoint.Define(stage, '/World/hinge')
    joint.CreateBody0Rel().SetTargets(['/World/item'])
    joint.CreateBody1Rel().SetTargets(['/World/lid'])
    joint.CreateLowerLimitAttr(-170)
    joint.CreateUpperLimitAttr(0)
    stage.GetRootLayer().Save()
    cfg = {'stage': 'scene.usda', 'articulation_prim': '/World/robot',
           'camera_prims': {}, 'finger_prims': [], 'initial_joint_positions': {'robot_joint': .345},
           'initial_object_poses': {'/World/clutter': {'position': [.4, .2, 1.1], 'quaternion_wxyz': [1, 0, 0, 0]}},
           'task_articulations': [{'prim_path': '/World/item', 'position': [.2, .1, 1.1],
                                   'quaternion_wxyz': [1, 0, 0, 0], 'initial_joint_positions': {'hinge': -1.6}}]}
    write(tmp_path/'isaacsim.json', cfg)
    return cfg


def test_motion_preserves_physics_robot_and_hinge_and_supports_chaining(tmp_path):
    cfg = make_stage(tmp_path)
    from pxr import Gf, Usd, UsdGeom
    spec = interface()
    stage = Usd.Stage.Open(str(tmp_path/'scene.usda'))
    before = stage.GetPrimAtPath('/World/hinge').GetAttribute('physics:lowerLimit').Get()
    edit_stage(tmp_path, spec, {'support': {'translation_m': [0, 0, .03]},
                              'item': {'translation_m': [-.06, 0, 0], 'rotation_deg': [0, 0, 90]}})
    moved = read(tmp_path/'isaacsim.json')
    assert moved['initial_joint_positions'] == cfg['initial_joint_positions']
    assert moved['task_articulations'][0]['initial_joint_positions'] == {'hinge': -1.6}
    assert moved['task_articulations'][0]['position'] == pytest.approx([.14, .1, 1.13])
    assert moved['initial_object_poses']['/World/clutter']['position'] == pytest.approx([.4, .2, 1.13])
    cache = UsdGeom.XformCache()
    assert list(cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/robot')).ExtractTranslation()) == [2, 0, 0]
    assert stage.GetPrimAtPath('/World/hinge').GetAttribute('physics:lowerLimit').Get() == before
    assert stage.GetPrimAtPath('/World/item').GetAttribute('physics:mass').Get() == 2
    first = cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/lid'))
    edit_stage(tmp_path, spec, {'support': {'translation_m': [0, 0, -.03]}})
    cache.Clear()
    second = cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/lid'))
    assert Gf.IsClose(second, first*Gf.Matrix4d().SetTranslate(Gf.Vec3d(0, 0, -.03)), 1e-9)
    assert read(tmp_path/'isaacsim.json')['task_articulations'][0]['position'] == pytest.approx([.14, .1, 1.1])


def test_particle_fluid_reset_and_usd_points_follow_attached_object(tmp_path):
    import numpy as np
    pytest.importorskip('pxr.Usd')
    from pxr import Usd, UsdGeom

    cfg = make_stage(tmp_path)
    stage = Usd.Stage.Open(str(tmp_path/'scene.usda'))
    points = UsdGeom.Points.Define(stage, '/World/water')
    points.CreatePointsAttr([(0.3, 0.1, 1.1)])
    stage.GetRootLayer().Save()
    (tmp_path/'fluid').mkdir()
    np.savez(tmp_path/'fluid/water.npz',
             positions=np.asarray([[0.3, 0.1, 1.1]], dtype=np.float32),
             velocities=np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
             marker=np.asarray([42], dtype=np.int32))
    cfg['particle_fluids'] = [{'particles_prim': '/World/water',
                               'reset_file': 'fluid/water.npz'}]
    write(tmp_path/'isaacsim.json', cfg)
    spec = interface()
    spec['particle_attachments'] = [{'object': 'item',
                                     'particles_prim': '/World/water',
                                     'reset_file': 'fluid/water.npz'}]

    edit_stage(tmp_path, spec, {'item': {'translation_m': [-0.06, 0, 0],
                                        'rotation_deg': [0, 0, 90]}})

    with np.load(tmp_path/'fluid/water.npz') as reset:
        np.testing.assert_allclose(reset['positions'], [[0.14, 0.2, 1.1]], atol=1e-6)
        np.testing.assert_allclose(reset['velocities'], [[0, 1, 0]], atol=1e-6)
        np.testing.assert_array_equal(reset['marker'], [42])
    stage = Usd.Stage.Open(str(tmp_path/'scene.usda'))
    np.testing.assert_allclose(UsdGeom.Points(stage.GetPrimAtPath('/World/water'))
                               .GetPointsAttr().Get(), [[0.14, 0.2, 1.1]], atol=1e-6)


def test_reject_broken_articulation_and_robot_move(tmp_path):
    make_stage(tmp_path)
    spec = interface()
    spec['objects']['item']['prim_paths'] = ['/World/item']
    with pytest.raises(ValueError, match='breaks joint'):
        edit_stage(tmp_path, spec, {'item': {'translation_m': [.1, 0, 0]}})
    spec = interface()
    spec['objects']['item']['prim_paths'].append('/World/robot')
    with pytest.raises(ValueError, match='protected'):
        edit_stage(tmp_path, spec, {})
