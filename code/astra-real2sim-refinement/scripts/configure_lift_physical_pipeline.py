#!/usr/bin/env python3
"""Create a separate scene-generation config requiring Isaac physical replay."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modeling_agent.config import load_config


def configure(source, destination, run_root):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or destination.exists():
        raise ValueError('Use a new config path; existing configurations are never replaced')
    config = load_config(source)
    new_root = Path(run_root).resolve()
    if (new_root == config.run_root or new_root.is_relative_to(config.run_root)
            or config.run_root.is_relative_to(new_root)):
        raise ValueError('Physical replay needs a separate run root')
    raw = json.loads(source.read_text())
    raw['run_root'] = str(Path(run_root).resolve())
    raw['prompt_file'] = str((source.parent/raw['prompt_file']).resolve() if 'prompt_file' in raw
                             else ROOT/'modeling_agent/prompts/modeling.md')
    for task in raw['tasks']:
        task['input_dir'] = str((source.parent/task['input_dir']).resolve())
    contract = (ROOT/'modeling_agent/prompts/lift_physical_replay.md').read_text()
    raw['shared_context'] = raw.get('shared_context', '') + '\n\n' + contract.replace('{REPO_ROOT}', str(ROOT))
    acceptance = raw.setdefault('acceptance', {})
    acceptance['required_files'] = list(dict.fromkeys(config.acceptance['required_files'] + [
        'physical_replay/physics.json', 'physical_replay/reference.npz',
        'physical_replay/physics_cache.npz', 'physical_replay/frame_map.json',
        'physical_replay/frame_map.csv', 'physical_replay/settings.json',
        'physical_replay/calibration.json', 'scene.usd', 'isaacsim.json']))
    acceptance['required_checks'] = list(dict.fromkeys(config.acceptance['required_checks'] + ['physical_robot_replay']))
    previous = config.acceptance['validator_command']
    acceptance['validator_command'] = [sys.executable, str(ROOT/'scripts/verify_lift_physical_replay.py'),
                                        '--previous-validator', json.dumps(previous)]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(raw, indent=2)+'\n')
    load_config(destination)
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output-config', type=Path, required=True)
    parser.add_argument('--run-root', type=Path, required=True)
    args = parser.parse_args()
    print(configure(args.config, args.output_config, args.run_root))
