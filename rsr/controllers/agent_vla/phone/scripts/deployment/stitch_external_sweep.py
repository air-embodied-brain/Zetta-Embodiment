"""Group external sweep videos by x, with y rows and yaw columns."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def stitch(root, output, x, cells, ffmpeg):
    ys = [-0.03, 0, 0.03]
    rotations = [-5, 0, 5]
    streams = []
    for y in ys:
        for rotation in rotations:
            job = cells[(x, y, rotation)]
            path = root/Path(job['output']).name/'rollout001/rollout_video/external_side_front.mp4'
            cap = cv2.VideoCapture(str(path))
            fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not cap.isOpened() or fps <= 0 or count < 1:
                raise ValueError(f'Invalid video: {path}')
            streams.append(dict(cap=cap, fps=fps, count=count, index=-1,
                                path=str(path), y=y, rotation=rotation, variant=Path(job['output']).name))
    frames = round(max(s['count']/s['fps'] for s in streams)*20)
    name = f'x_{"p" if x >= 0 else "m"}{abs(round(x*100)):02d}cm.mp4'
    target = output/name
    if target.exists():
        raise FileExistsError(target)
    proc = subprocess.Popen([ffmpeg, '-y', '-v', 'error', '-f', 'rawvideo',
        '-pix_fmt', 'rgb24', '-s', '1920x1188', '-r', '20', '-i', '-',
        '-an', '-c:v', 'libx264', '-threads', '4', '-preset', 'fast', '-crf', '18',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(target)], stdin=subprocess.PIPE)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 22)
    header_font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 26)
    try:
        for n in range(frames):
            canvas = Image.new('RGB', (1920, 1188), '#151515')
            draw = ImageDraw.Draw(canvas)
            draw.text((20, 4), f'Fixed x = {x*100:+.0f} cm', font=header_font, fill='white')
            for i, s in enumerate(streams):
                wanted = min(int(n/20*s['fps']+1e-6), s['count']-1)
                while s['index'] < wanted:
                    ok, s['frame'] = s['cap'].read()
                    if not ok:
                        raise RuntimeError(f'Decode failed: {s["path"]}')
                    s['index'] += 1
                row, col = divmod(i, 3)
                rgb = cv2.cvtColor(cv2.resize(s['frame'], (640, 360)), cv2.COLOR_BGR2RGB)
                canvas.paste(Image.fromarray(rgb), (640*col, 396*row+36))
                label = f'y={s["y"]*100:+.0f} cm  yaw={s["rotation"]:+.0f} deg'
                draw.text((640*col+10, 396*row+5), label, font=font, fill='white')
            if n == 0:
                canvas.save(target.with_suffix('.png'))
            proc.stdin.write(canvas.tobytes())
    finally:
        proc.stdin.close()
        for s in streams:
            s['cap'].release()
    if proc.wait():
        raise RuntimeError(f'Encoder failed: {target}')
    report = dict(output=str(target), x_cm=x*100, rows_y_cm=[-3,0,3],
                  columns_yaw_deg=rotations, frames=frames, fps=20, resolution=[1920,1188],
                  sources=[{k:s[k] for k in ('path','variant','y','rotation')} for s in streams])
    target.with_suffix('.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--ffmpeg', required=True)
    p.add_argument('--force', action='store_true', help='replace existing comparison outputs')
    a = p.parse_args()
    root = a.root.resolve()
    jobs = json.loads((root/'sweep_plan.json').read_text())['jobs']
    cells = {}
    for job in jobs:
        change, = job['changes'].values()
        x, y, _ = change['translation_m']
        rotation = change['rotation_deg'][2]
        key = (round(x,6),round(y,6),rotation)
        if key in cells:
            raise ValueError(f'Duplicate cell: {key}')
        cells[key] = job
    output = root/'external_comparisons'
    output.mkdir(exist_ok=True)
    if a.force:
        for x in (0.06, 0.03, 0, -0.03):
            name = f'x_{"p" if x >= 0 else "m"}{abs(round(x*100)):02d}cm'
            for suffix in ('.mp4', '.png', '.json'):
                (output/(name+suffix)).unlink(missing_ok=True)
        (output/'index.json').unlink(missing_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        reports = list(pool.map(lambda x: stitch(root,output,x,cells,a.ffmpeg), [0.06,0.03,0,-0.03]))
    (output/'index.json').write_text(json.dumps(reports,indent=2)+'\n')
    print(json.dumps(reports,indent=2))


if __name__ == '__main__':
    main()
