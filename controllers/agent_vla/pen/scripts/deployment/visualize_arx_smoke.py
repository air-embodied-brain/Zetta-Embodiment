#!/usr/bin/env python3
"""Combine deployment smoke frames into a comparison sheet and animated GIF."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('smoke_dir', type=Path)
    args = parser.parse_args()
    root = args.smoke_dir
    report = json.loads((root / 'smoke_result.json').read_text())
    if report['status'] != 'passed':
        raise ValueError('visualization requires a completed smoke')
    steps = report['steps']
    cameras = ('front_rgb', 'left_rgb', 'right_rgb')

    def row(prefix, label):
        result = Image.new('RGB', (960, 260), 'white')
        draw = ImageDraw.Draw(result)
        for index, camera in enumerate(cameras):
            with Image.open(root / f'{prefix}_{camera}.png') as frame:
                result.paste(frame, (320 * index, 20))
            draw.text((320 * index + 5, 3), f'{label}: {camera}', fill='black')
        return result

    sheet = Image.new('RGB', (960, 780), 'white')
    for index, (prefix, label) in enumerate((
        ('reset_0', 'Initial reset'),
        (f'step_{steps - 1:03d}', f'After {steps} actions'),
        ('reset_1', 'Second reset'),
    )):
        sheet.paste(row(prefix, label), (0, 260 * index))
    sheet.save(root / 'reset_actions_reset.png')
    sequence = ['reset_0'] + [f'step_{i:03d}' for i in range(steps)] + ['reset_1']
    frames = [row(prefix, prefix) for prefix in sequence]
    frames[0].save(root / 'rollout.gif', save_all=True,
                   append_images=frames[1:], duration=200, loop=0)


if __name__ == '__main__':
    main()
