"""Preserve the superseded replay and deliver the source-hinge-preserving replay."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from deliver_room_replays import ROOT, deliver

base = ROOT/'runs/close-computer-room-v2'
out = base/'artifacts'
candidates = sorted((base/'physical_replay_work').glob('replay*/physics.json'), key=lambda p:p.stat().st_mtime)
report = json.loads(candidates[-1].read_text())
hinge = report['preserved_task_joint_properties']['lid_hinge']
assert report['passed'] and report['complete_episode']
assert hinge['angular']['stiffness'] == 0
assert np.isclose(hinge['angular']['damping'], .08)
assert np.isclose(hinge['joint_friction'], .33)
backup = base/'physical_replay_work/previous_zero_damping_delivery'
backup.mkdir(exist_ok=False)
for relative in ('physical_replay', 'sim_rgb', 'frame_map.json', 'physical_replay_acceptance.json', 'PHYSICAL_REPLAY.md', 'portable_scene.zip'):
    current = out/relative
    if current.exists():
        shutil.move(str(current), str(backup/relative))
deliver('close-computer')
with np.load(out/'physical_replay/physics_cache.npz') as cache:
    paths = cache['body_paths'].tolist()
    rotations = cache['body_transforms'][:, :, :3, :3]
    base_rotation = rotations[:, paths.index('/PlacedRobot/Bodies/laptop_base')]
    display_rotation = rotations[:, paths.index('/PlacedRobot/Bodies/laptop_display')]
    relative = np.einsum('nji,njk->nik', base_rotation, display_rotation)
    angle = -Rotation.from_matrix(relative).as_euler('xyz')[:, 1]
    samples = []
    for time in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10):
        index = np.argmin(abs(cache['time_s']-time))
        samples.append({'time_s': float(cache['time_s'][index]), 'opening_rad': float(angle[index])})
evidence = {'preserved_source_hinge_properties': hinge,
            'root_cause': 'Replay initialization overwrote the original angular damping with zero; scene USD already matched the original.',
            'opening_samples': samples,
            'robot_laptop_contact_samples': {pair: count for pair, count in report['contacts']['pairs'].items()
                if 'laptop' in pair and any(link in pair for link in ('left_link', 'right_link'))},
            'complete_episode': report['complete_episode'], 'physics_passed': report['passed']}
(out/'physical_replay/hinge_preservation.json').write_text(json.dumps(evidence, indent=2)+'\n')
with (out/'PHYSICAL_REPLAY.md').open('a') as stream:
    stream.write('\nOriginal laptop hinge retained: angular stiffness 0, damping 0.08, native joint friction 0.33. '
                 'The source is a passive damped hinge, not a spring. The replay no longer zeros its damping. '
                 'See physical_replay/hinge_preservation.json for opening angles and robot contact evidence.\n')
for script in ('compare_room_replay.py', 'audit_room_replay.py', 'check_room_replay_delivery.py'):
    subprocess.run([sys.executable, '-B', str(ROOT/'scripts'/script), 'close-computer'], check=True)
