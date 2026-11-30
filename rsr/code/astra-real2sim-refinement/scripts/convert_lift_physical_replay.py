#!/usr/bin/env python3
"""Deterministically replay and package an existing LIFT scene; no generation agent."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modeling_agent.isaac_replay.trajectory import sha256
from scripts.verify_lift_physical_replay import verify


def package(source, replay, destination):
    """Copy exactly the simulator's hashed USD closure, never legacy replay files."""
    report = json.loads((replay/'physics.json').read_text())
    destination.mkdir(parents=True, exist_ok=False)
    for name, expected in report['scene_dependency_sha256'].items():
        src = (source/name).resolve()
        if not src.is_relative_to(source.resolve()) or sha256(src) != expected:
            raise ValueError('Source dependency changed: '+name)
        dst = destination/name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    if sha256(source/'isaacsim.json') != report['input_sha256']['binding']:
        raise ValueError('Source binding changed')
    shutil.copyfile(source/'isaacsim.json', destination/'isaacsim.json')
    shutil.copytree(replay, destination/'physical_replay', ignore=shutil.ignore_patterns('warp'))
    shutil.copytree(replay/'sim_rgb', destination/'sim_rgb')
    result = {'physical_robot_replay': False, 'source_bundle': str(source.resolve())}
    try:
        result.update(verify(destination))
    except (ValueError, KeyError, OSError) as exc:
        result['error'] = str(exc)
    (destination/'physical_acceptance.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--episode', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New conversion directory')
    parser.add_argument('--isaac-python', type=Path, required=True)
    parser.add_argument('--settings', type=Path, default=ROOT/'configs/lift.physical-replay.json')
    parser.add_argument('--calibration', type=Path, default=ROOT/'robot/lift_camera_baseline_v1.json')
    parser.add_argument('--urdf', type=Path, default=ROOT/'local_assets/lift/lift.urdf')
    parser.add_argument('--gpu', type=int, default=1)
    args = parser.parse_args()
    source, output = args.bundle.resolve(), args.output.resolve()
    if output == source or output.is_relative_to(source):
        parser.error('Output must be outside the source bundle')
    output.mkdir(parents=True, exist_ok=False)
    replay = output/'replay'
    command = [str(args.isaac_python), str(ROOT/'scripts/replay_lift_isaac.py'),
               '--bundle', str(source), '--episode', str(args.episode.resolve()),
               '--output', str(replay), '--settings', str(args.settings.resolve()),
               '--calibration', str(args.calibration.resolve()), '--urdf', str(args.urdf.resolve()),
               '--gpu', str(args.gpu)]
    (output/'command.json').write_text(json.dumps(command, indent=2)+'\n')
    with (output/'isaac.log').open('w') as log:
        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    if not (replay/'sim_rgb').is_dir():
        raise RuntimeError('Replay did not finish; see '+str(output/'isaac.log'))
    result = package(source, replay, output/'artifacts')
    print(json.dumps(result, indent=2))
    return 0 if completed.returncode == 0 and result['physical_robot_replay'] else 1


if __name__ == '__main__':
    sys.exit(main())
