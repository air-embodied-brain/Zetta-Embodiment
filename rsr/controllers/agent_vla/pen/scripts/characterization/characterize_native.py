"""Record native journals and annotate existing external videos without replay."""
import argparse
import json
from pathlib import Path

from scripts.characterization.pickup import journal_frames, record_episode, compose_pose
from scripts.characterization.visualize_sweep import visualize
from robots.arx.evolution_result import authoritative_success


def characterize(rollout, target, episode_id):
    frames = journal_frames(rollout / 'private/gateway/journal.sqlite3')
    rows = record_episode(frames, target, episode_id,
                          authoritative_success(rollout / 'private/gateway/journal.sqlite3'))
    by_index = {f['step_index']: f['geometry'] for f in frames}
    visual_rows = []
    for row in rows:
        geometry = by_index[row['frame_index']]
        target_id = target.get('target_object_id', geometry['target_object_id'])
        world = compose_pose(geometry['task_objects'][target_id], target['target_local_pose'])
        grasp = geometry['gripper_pose']['position_m']
        visual_rows.append(dict(row, ideal_target_world_position_m=world['position_m'],
                                grasp_world_position_m=grasp,
                                ideal_target_relative_to_grasp_m=[a-b for a,b in zip(world['position_m'],grasp)]))
    output = rollout / 'characterization'
    output.mkdir(exist_ok=True)
    (output / 'world_pose_sidecar.json').write_text(json.dumps(visual_rows, indent=2)+'\n')
    visualize(rollout, visual_rows)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', action='append', type=Path, required=True)
    p.add_argument('--target', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--append', action='store_true')
    a = p.parse_args()
    if a.output.exists() and not a.append:
        raise FileExistsError(a.output)
    target = json.loads(a.target.read_text())
    rows = []
    for root in a.root:
        for journal in sorted(root.rglob('private/gateway/journal.sqlite3')):
            rollout = journal.parents[2]
            episode_id = str(rollout.relative_to(root))
            # Preserve ordinary episode IDs for the sweep; disambiguate other roots.
            if len(a.root) > 1:
                episode_id = root.name + '/' + episode_id
            episode_rows = characterize(rollout, target, episode_id)
            rows.extend(episode_rows)
            print(f'{episode_id}: {len(episode_rows)} records', flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('a' if a.append else 'w') as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False)+'\n')
    print(f'Wrote {len(rows)} records to {a.output}', flush=True)


if __name__ == '__main__':
    main()
