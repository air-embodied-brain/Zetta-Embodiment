"""Stitch labeled camera rows at native elapsed time, holding shorter streams."""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--row', action='append', nargs=4, required=True,
                   metavar=('LABEL', 'FRONT', 'LEFT', 'RIGHT'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--ffmpeg', required=True)
    p.add_argument('--fps', type=int, default=30)
    a = p.parse_args()
    streams = []
    for label, *paths in a.row:
        for path in paths:
            cap = cv2.VideoCapture(path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not cap.isOpened() or fps <= 0 or count <= 0:
                raise ValueError(f'Invalid video: {path}')
            streams.append(dict(path=path, cap=cap, fps=fps, count=count,
                                duration=count/fps, index=-1, frame=None))
    duration = max(s['duration'] for s in streams)
    frames = int(np.ceil(duration*a.fps))
    width, height = 1920, 516*len(a.row)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 22)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [a.ffmpeg, '-y', '-loglevel', 'error', '-f', 'rawvideo',
           '-pixel_format', 'rgb24', '-video_size', f'{width}x{height}',
           '-framerate', str(a.fps), '-i', '-', '-an', '-c:v', 'libx264',
           '-preset', 'fast', '-crf', '19', '-pix_fmt', 'yuv420p',
           '-movflags', '+faststart', str(a.output)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for n in range(frames):
            t = n/a.fps
            canvas = Image.new('RGB', (width, height), (20, 20, 20))
            draw = ImageDraw.Draw(canvas)
            for i, s in enumerate(streams):
                target = min(int(t*s['fps']+1e-6), s['count']-1)
                while s['index'] < target:
                    ok, frame = s['cap'].read()
                    if not ok:
                        raise RuntimeError(f"Decode failed: {s['path']} frame {target}")
                    s['frame'] = frame
                    s['index'] += 1
                row, col = divmod(i, 3)
                rgb = cv2.cvtColor(cv2.resize(s['frame'], (640, 480)), cv2.COLOR_BGR2RGB)
                canvas.paste(Image.fromarray(rgb), (col*640, row*516+36))
                held = ' (final frame held)' if t >= s['duration'] else ''
                label = f'{a.row[row][0]} | {("Front", "Left", "Right")[col]} | {t:.2f}s{held}'
                draw.text((col*640+10, row*516+4), label, font=font, fill='white')
            if n == 0:
                canvas.save(a.output.with_suffix('.png'))
            proc.stdin.write(canvas.tobytes())
    finally:
        proc.stdin.close()
        for s in streams:
            s['cap'].release()
    if proc.wait() != 0:
        raise RuntimeError('FFmpeg failed')
    manifest = dict(output=str(a.output), fps=a.fps, frames=frames,
                    resolution=[width, height], alignment='elapsed time; hold final frame',
                    rows=a.row, sources=[{k:s[k] for k in ('path','fps','count','duration')} for s in streams])
    a.output.with_suffix('.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
