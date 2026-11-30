#!/usr/bin/env python3
"""Create a labeled, elapsed-time-aligned vertical comparison of three videos."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def probe(ffmpeg: str, path: Path) -> dict:
    proc = subprocess.run([ffmpeg, '-hide_banner', '-i', str(path), '-f', 'null', '-'],
                          capture_output=True, text=True)
    text = proc.stderr
    duration = re.search(r'Duration: (\d+):(\d+):(\d+(?:\.\d+)?)', text)
    video = re.search(r'Video:.*?,\s*(\d{2,5})x(\d{2,5}).*?,\s*([\d.]+) fps', text)
    if duration is None or video is None:
        raise ValueError(f'Unable to read video metadata: {path}')
    seconds = int(duration[1]) * 3600 + int(duration[2]) * 60 + float(duration[3])
    return {'path': str(path), 'duration_s': seconds, 'width': int(video[1]),
            'height': int(video[2]), 'fps': float(video[3])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--videos', nargs=3, required=True, type=Path)
    parser.add_argument('--labels', nargs=3, required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--ffmpeg', required=True)
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument('--fps', type=int, default=30)
    args = parser.parse_args()

    sources = [probe(args.ffmpeg, path.resolve(strict=True)) for path in args.videos]
    duration = max(source['duration_s'] for source in sources)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 24)

    with tempfile.TemporaryDirectory(prefix='external-triplet-') as temp:
        temp_path = Path(temp)
        for index, label in enumerate(args.labels):
            image = Image.new('RGB', (args.width, 40), '#202020')
            ImageDraw.Draw(image).text((14, 7), label, font=font, fill='white')
            image.save(temp_path / f'label{index}.png')

        command = [args.ffmpeg, '-y', '-v', 'error']
        for path in args.videos:
            command += ['-i', str(path.resolve())]
        for index in range(3):
            command += ['-loop', '1', '-framerate', str(args.fps), '-t', str(duration),
                        '-i', str(temp_path / f'label{index}.png')]

        filters = []
        panels = []
        for index in range(3):
            filters.append(
                f'[{index}:v]fps={args.fps},tpad=stop_mode=clone:stop_duration={duration},'
                f'trim=duration={duration},setpts=PTS-STARTPTS,scale={args.width}:{args.height},'
                f'setsar=1,pad={args.width}:{args.height + 40}:0:40:color=0x202020[v{index}]')
            filters.append(f'[{index + 3}:v]format=rgb24[label{index}]')
            filters.append(f'[v{index}][label{index}]overlay=0:0:shortest=1[p{index}]')
            panels.append(f'[p{index}]')
        filters.append(f'{"".join(panels)}vstack=inputs=3[out]')
        command += ['-filter_complex', ';'.join(filters), '-map', '[out]', '-an',
                    '-t', str(duration), '-r', str(args.fps), '-c:v', 'libx264', '-crf', '18',
                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(args.output)]
        subprocess.run(command, check=True)

    report = {'schema_version': 'arx.external_video_triplet.v1',
              'output': str(args.output.resolve()), 'labels': args.labels,
              'sources': sources, 'alignment': 'elapsed time; hold final frame',
              'duration_s': duration, 'fps': args.fps,
              'resolution': [args.width, args.height * 3 + 120]}
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
