"""Characterize reconstructed sweep poses and annotate external proximity frames."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.characterization.pickup import record_episode


def project(point, camera):
    eye = np.asarray(camera['eye_world_m'], dtype=float)
    forward = np.asarray(camera['focus_world_m'], dtype=float)-eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    delta = np.asarray(point)-eye
    depth = float(delta @ forward)
    if depth <= 0:
        raise ValueError('Point is behind the external camera')
    width, height = camera['resolution']
    focal = height/(2*math.tan(math.radians(45)/2))
    return np.array([width/2+focal*(delta @ right)/depth,
                     height/2-focal*(delta @ up)/depth])


def annotate(rgb, row, camera, title):
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 22)
    draw.rectangle((0, 0, image.width, 110), fill='#141923')
    draw.text((18, 10), title, font=font, fill='white')
    if row is None:
        draw.text((18, 46), 'No proximity frame: grasp never comes within 15 cm', font=font, fill='#ffca70')
        return np.asarray(image)
    # The external video path is retained for historical replay artifacts.
    # New recorder rows intentionally contain only local 6D poses.
    if 'grasp_world_position_m' not in row or 'ideal_target_world_position_m' not in row:
        raise ValueError('external-video projection requires a recorded world-pose sidecar')
    grasp = project(row['grasp_world_position_m'], camera)
    target = project(row['ideal_target_world_position_m'], camera)
    draw.text((18, 43), f"PROXIMITY FRAME {row['frame_index']} | distance {row['distance_m']*100:.2f} cm | "
              f"episode {'SUCCESS' if row['success'] else 'FAILURE'}", font=font, fill='white')
    delta = np.asarray(row['ideal_target_relative_to_grasp_m'])*100
    draw.text((18, 76), f'Grasp -> ideal target (world XYZ): [{delta[0]:+.2f}, {delta[1]:+.2f}, {delta[2]:+.2f}] cm', font=font, fill='#ffdf70')
    draw.line([tuple(grasp), tuple(target)], fill='#ffdf70', width=4)
    direction = target-grasp
    if np.linalg.norm(direction) > 1:
        direction /= np.linalg.norm(direction)
        side = np.array([-direction[1], direction[0]])
        draw.polygon([tuple(target), tuple(target-14*direction+6*side),
                      tuple(target-14*direction-6*side)], fill='#ffdf70')
    for point, color, label, offset in [(grasp, '#00e5ff', 'Grasp point', (18, 26)),
                                         (target, '#ff5599', 'Ideal target', (18, -48))]:
        x, y = point
        draw.ellipse((x-8,y-8,x+8,y+8),fill=color,outline='white',width=2)
        label_xy=(x+offset[0], y+offset[1])
        draw.line([tuple(point), label_xy], fill=color, width=2)
        draw.text(label_xy, label, font=font, fill=color, stroke_width=2, stroke_fill='#101010')
    return np.asarray(image)


def visualize(rollout, rows):
    output = rollout/'characterization'
    video = rollout/'rollout_video/external_side_front.mp4'
    camera_report = json.loads(video.with_suffix('.json').read_text())
    camera = camera_report['camera']
    proximity = next((r for r in rows if r['frame_kind']=='proximity_frame'), None)
    reader = imageio.get_reader(video)
    fps = reader.get_meta_data()['fps']
    target = output/'external_proximity.mp4'
    title = rollout.parent.name+' / '+rollout.name
    count = 0
    snapshot = None
    with imageio.get_writer(target, fps=fps, codec='libx264', quality=8,
                           macro_block_size=1, ffmpeg_params=['-threads', '2']) as writer:
        for index, rgb in enumerate(reader):
            count += 1
            if proximity is not None and index == proximity['frame_index']:
                snapshot = annotate(rgb, proximity, camera, title)
                Image.fromarray(snapshot).save(output/'proximity.png')
                # Hold the annotated selected frame for two seconds for inspection.
                for _ in range(round(2*fps)):
                    writer.append_data(snapshot)
            writer.append_data(annotate(rgb, None, camera, title) if proximity is None else rgb)
    reader.close()
    if count != camera_report['frames'] or (proximity is not None and snapshot is None):
        raise ValueError(f'Video/pose frame mismatch for {rollout}')
    report = dict(episode_id=rows[0]['episode_id'] if rows else title,
                  source_frames=count, proximity_frame_index=proximity['frame_index'] if proximity else None,
                  output_video=str(target), hold_seconds=2 if proximity else 0,
                  projection='external camera look-at, 45 degree vertical FOV',
                  proximity_pixels={k: project(proximity[field], camera).tolist() for k, field in
                                    [('ideal_target', 'ideal_target_world_position_m'), ('grasp', 'grasp_world_position_m')]} if proximity else None)
    (output/'visualization.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    output = root/'characterization'
    target = json.loads((output/'contact_target.json').read_text())
    episodes, all_rows, work, summary = [], [], [], []
    for rollout in sorted(root.glob('variant_*/rollout*')):
        if not (rollout/'result.json').is_file():
            continue
        report = json.loads((rollout/'characterization/replay.json').read_text())
        poses = rollout/'characterization/poses.jsonl'
        episode_id = rollout.parent.name+'/'+rollout.name
        frames = [json.loads(line) for line in poses.read_text().splitlines()]
        rows = record_episode(frames, target, episode_id, report['success'])
        for row in rows:
            row['pose_source'] = report['source']
            row['replay_max_state_abs_error'] = report['replay_max_state_abs_error']
        episodes.append(dict(episode_id=episode_id, success=report['success'], poses=str(poses)))
        all_rows.extend(rows)
        work.append((rollout, rows))
        summary.append(dict(episode_id=episode_id, success=report['success'],
                            reached_thresholds_m=[r['threshold_m'] for r in rows],
                            proximity_frame_index=rows[0]['frame_index'] if rows else None,
                            replay_max_state_abs_error=report['replay_max_state_abs_error']))
    (output/'episodes.json').write_text(json.dumps(episodes, indent=2)+'\n')
    with (output/'records.jsonl').open('w') as stream:
        for row in all_rows:
            stream.write(json.dumps(row, allow_nan=False)+'\n')
    with ThreadPoolExecutor(max_workers=4) as pool:
        visuals = list(pool.map(lambda item: visualize(*item), work))
    result = dict(episodes=len(episodes), records=len(all_rows),
                  episodes_with_proximity=sum(bool(r['reached_thresholds_m']) for r in summary),
                  successes=sum(r['success'] for r in summary), episodes_detail=summary,
                  visualizations=visuals)
    (output/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('episodes_detail', 'visualizations')}))


if __name__ == '__main__':
    main()
