"""Replace PickUpPens delivery replay with the matching cropped episode."""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('/opt/zetta-rsr/code/Agentic-Embodied/real_rollouts/pen/episode000_cropped')

def replace(name):
    base = ROOT/'runs'/f'{name}-room-v2'
    out = base/'artifacts'
    replay = base/'physical_replay_work/cropped_replay'
    report = json.loads((replay/'physics.json').read_text())
    if not report['passed'] or not report['complete_episode']:
        raise ValueError(f'{name}: cropped replay did not pass full-episode physics gates')
    backup = base/'physical_replay_work/previous_full_episode_delivery'
    backup.mkdir(exist_ok=True)
    for relative in ['physical_replay', 'sim_rgb', 'frame_map.json', 'physical_replay_acceptance.json', 'PHYSICAL_REPLAY.md']:
        current = out/relative
        if current.exists():
            target = backup/relative
            if target.exists():
                raise FileExistsError(f'Preserving prior output; refusing overwrite: {target}')
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(current), str(target))
    shutil.copytree(replay, out/'physical_replay', ignore=shutil.ignore_patterns('warp','__pycache__'))
    shutil.copytree(replay/'sim_rgb', out/'sim_rgb')
    shutil.copy2(replay/'frame_map.json', out/'frame_map.json')
    shutil.copy2(ROOT/'scripts/verify_lift_physical_replay.py', out/'scripts/verify_lift_physical_replay.py')
    result = __import__('subprocess').run(
        [sys.executable, '-B', str(ROOT/'scripts/verify_lift_physical_replay.py'), str(out), '--episode', str(SOURCE)],
        capture_output=True, text=True)
    acceptance = {'complete_episode': report['complete_episode'], 'physics_passed': report['passed'],
                  'independent_validator_passed': result.returncode == 0,
                  'independent_validator_output': result.stdout+result.stderr,
                  'source_episode': str(SOURCE), 'source_states_sha256': report['input_sha256']['states'],
                  'task_success_certified': False, 'lift_offset_m': .4, 'lighting_intensity_scale': .5,
                  'estimated_shoulder_joint2_effort_Nm': 40, 'robot_gravity_compensation': False}
    if result.returncode:
        raise RuntimeError(f'{name}: independent validator failed: {result.stdout}{result.stderr}')
    (out/'physical_replay_acceptance.json').write_text(json.dumps(acceptance, indent=2)+'\n')
    (out/'PHYSICAL_REPLAY.md').write_text(
        '# Full episode native room replay\n\n'+json.dumps(acceptance, indent=2)+'\n\n'
        'Source is the cropped FoundationPose episode. The joint lift is welded at the episode initial measured height +0.40 m; raw states remain unchanged. '
        'All light intensities are 50% of imported originals. Force limits, tracking and penetration gates are unchanged. '
        'Shoulder joint-2 40 Nm is an estimate, not a hardware specification; ideal gravity compensation is disabled. Task success is not certified.\n\n'
        'Use conda environment zetta-isaacsim, elevated NVIDIA GPU access, and `export OMNI_KIT_ACCEPT_EULA=Y`. '
        'See physical_replay/REPRODUCE.md for full native replay.\n')
    return acceptance

if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1] not in {'pickuppens','pickuppens-original'}:
        raise SystemExit('usage: replace_room_task_replay.py pickuppens|pickuppens-original')
    print(json.dumps(replace(sys.argv[1]), indent=2))
