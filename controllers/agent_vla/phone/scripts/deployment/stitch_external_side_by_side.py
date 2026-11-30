"""Stack two labeled external-view videos, aligned by elapsed time."""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--top', nargs=2, required=True, metavar=('LABEL', 'VIDEO'))
    p.add_argument('--bottom', nargs=2, required=True, metavar=('LABEL', 'VIDEO'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--ffmpeg', required=True)
    p.add_argument('--fps', type=int, default=20)
    a = p.parse_args()

    streams = []
    for label, path in (a.top, a.bottom):
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or fps <= 0 or count <= 0:
            raise ValueError(f'Invalid video: {path}')
        streams.append(dict(label=label, path=path, cap=cap, fps=fps, count=count,
                            duration=count/fps, index=-1, frame=None))

    duration = max(s['duration'] for s in streams)
    frame_count = int(np.ceil(duration*a.fps))
    width, row_height, label_height = 1280, 756, 36
    height = 2*(row_height+label_height)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 22)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen([a.ffmpeg, '-y', '-loglevel', 'error', '-f', 'rawvideo',
        '-pixel_format', 'rgb24', '-video_size', f'{width}x{height}', '-framerate', str(a.fps),
        '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '19',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(a.output)], stdin=subprocess.PIPE)
    try:
        for n in range(frame_count):
            t = n/a.fps
            canvas = Image.new('RGB', (width, height), (20, 20, 20))
            draw = ImageDraw.Draw(canvas)
            for row, s in enumerate(streams):
                target = min(int(t*s['fps']), s['count']-1)
                while s['index'] < target:
                    ok, frame = s['cap'].read()
                    if not ok:
                        raise RuntimeError(f"Decode failed: {s['path']} frame {target}")
                    s['frame'] = frame
                    s['index'] += 1
                resized = cv2.resize(s['frame'], (width, row_height), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                canvas.paste(Image.fromarray(rgb), (0, row*(row_height+label_height)+label_height))
                held = ' | final frame held' if t >= s['duration'] else ''
                draw.text((10, row*(row_height+label_height)+5),
                          f"{s['label']} | {t:.2f}s{held}", font=font, fill='white')
            if n == 0:
                canvas.save(a.output.with_suffix('.png'))
            proc.stdin.write(canvas.tobytes())
    finally:
        proc.stdin.close()
        for s in streams:
            s['cap'].release()
    if proc.wait() != 0:
        raise RuntimeError('FFmpeg failed')
    manifest = dict(output=str(a.output), fps=a.fps, frames=frame_count,
        resolution=[width, height], alignment='elapsed time; hold shorter final frame',
        rows=[{'label': s['label'], 'path': s['path']} for s in streams],
        sources=[{k: s[k] for k in ('path', 'fps', 'count', 'duration')} for s in streams])
    a.output.with_suffix('.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
