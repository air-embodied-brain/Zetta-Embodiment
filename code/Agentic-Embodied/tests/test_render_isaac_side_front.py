import importlib.util
import sqlite3
import sys
import json
from types import SimpleNamespace
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/deployment/render_isaac_side_front.py'
SPEC = importlib.util.spec_from_file_location('render_isaac_side_front', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_robot_bounds_exclude_room_and_disconnected_task(tmp_path, monkeypatch):
    class Prim:
        def __init__(self, path):
            self.path = path
        def IsValid(self):
            return True
        def IsA(self, schema):
            return self.path in joints

    joints = {'joint1': ['/robot/base', '/robot/arm'],
              'joint2': ['/robot/arm', '/robot/hand'],
              'task_joint': ['/task/base', '/task/lid']}
    class Joint:
        def __init__(self, prim):
            self.bodies = joints[prim.path]
        def GetBody0Rel(self):
            return SimpleNamespace(GetTargets=lambda: self.bodies[:1])
        def GetBody1Rel(self):
            return SimpleNamespace(GetTargets=lambda: self.bodies[1:])

    monkeypatch.setitem(sys.modules, 'pxr', SimpleNamespace(UsdPhysics=SimpleNamespace(Joint=Joint)))
    boxes = {'/robot/base': ([10, 20, .4], [11, 21, 1]),
             '/robot/arm': ([10, 20, 1], [12, 21, 2]),
             '/robot/hand': ([11, 20, 1], [12, 21, 2]),
             '/room': ([-100, -100, -100], [100, 100, 100]),
             '/task/base': ([-20, -20, 0], [-19, -19, 1])}
    seen = []
    def world_bound(prim):
        seen.append(prim.path)
        low, high = boxes[prim.path]
        return SimpleNamespace(ComputeAlignedBox=lambda: SimpleNamespace(
            IsEmpty=lambda: False, GetMin=lambda: low, GetMax=lambda: high))
    env = SimpleNamespace(root=tmp_path, config={'articulation_prim': '/robot/base'},
                          _stage=SimpleNamespace(GetPrimAtPath=Prim,
                              Traverse=lambda: [Prim(p) for p in joints]))
    cache = SimpleNamespace(ComputeWorldBound=world_bound)
    # Exercise legacy joint discovery and the new manifest-based path.
    for manifest in (False, True):
        if manifest:
            (tmp_path / 'scene_roles.json').write_text(json.dumps({'roles': {
                'robot': ['/robot/base', '/robot/arm', '/robot/hand'], 'background': ['/room']}}))
        low, high = MODULE.robot_bounds(env, cache)
        np.testing.assert_allclose(low, [10, 20, .4])
        np.testing.assert_allclose(high, [12, 21, 2])
    assert '/room' not in seen and '/task/base' not in seen


def test_replay_uses_only_committed_intents(tmp_path):
    journal = tmp_path/'journal.sqlite3'
    db = sqlite3.connect(journal)
    db.execute('CREATE TABLE records (sequence INTEGER, kind TEXT, payload TEXT)')
    rows = [
        (1, 'step_intent', '{"step": 1, "target": [0, 1]}'),
        (2, 'step_commit', '{"step": 1}'),
        (3, 'private_evaluation', '{"step": 1, "measured_state": [0, 1]}'),
        (4, 'step_intent', '{"step": 2, "target": [4, 5]}'),
        (5, 'step_intent', '{"step": 3, "target": [6, 7]}'),
        (6, 'step_commit', '{"step": 3}'),
    ]
    db.executemany('INSERT INTO records VALUES (?, ?, ?)', rows)
    db.commit()
    db.close()

    steps, evaluations = MODULE.load_committed_steps(journal)
    assert [row[0] for row in steps] == [1, 3]
    assert steps[0][1].tolist() == [0, 1]
    assert steps[1][1].tolist() == [6, 7]
    assert evaluations[1]['measured_state'] == [0, 1]


def test_unmatched_commit_is_an_error(tmp_path):
    journal = tmp_path/'journal.sqlite3'
    db = sqlite3.connect(journal)
    db.execute('CREATE TABLE records (sequence INTEGER, kind TEXT, payload TEXT)')
    db.execute('INSERT INTO records VALUES (1, ?, ?)', ('step_commit', '{"step": 9}'))
    db.commit()
    db.close()
    try:
        MODULE.load_committed_steps(journal)
    except ValueError as exc:
        assert 'no step intent' in str(exc)
    else:
        raise AssertionError('missing intent must fail')
