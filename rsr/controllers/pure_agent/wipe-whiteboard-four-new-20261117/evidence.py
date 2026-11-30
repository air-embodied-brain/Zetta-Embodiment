"""Render post-run front views from the scored runtime frames."""
from pathlib import Path
import json
import sys

from PIL import Image, ImageDraw


def contact_sheet(rows, destination):
    view_width, view_height = 550, 360
    sheet = Image.new('RGB', (view_width * 2, (view_height + 30) * len(rows)), '#172029')
    draw = ImageDraw.Draw(sheet)
    for index, record in enumerate(rows):
        scene = record['scene']
        after = Path(record['front_after'])
        runtime_frames = after.parents[1]
        before = runtime_frames / '00000001' / 'front_rgb.png'
        erased_percent = record['evaluation']['erased_fraction'] * 100
        for column, (frame, title) in enumerate(
            ((before, f'{scene} | Initial'), (after, f'{scene} | After: {erased_percent:.2f}% erased'))
        ):
            y = index * (view_height + 30)
            x = column * view_width
            with Image.open(frame) as original:
                image = original.convert('RGB')
                image.thumbnail((view_width, view_height))
            sheet.paste(image, (x + (view_width - image.width) // 2, y + 30))
            draw.text((x + 12, y + 9), title, fill='#E8EFF6')
    sheet.save(destination, format='PNG')


if __name__ == '__main__':
    score_file, destination = map(Path, sys.argv[1:])
    rows = [json.loads(line) for line in score_file.read_text().splitlines()]
    renderable = [row for row in rows if row.get('front_after')]
    if not renderable:
        raise SystemExit('Scoring output lists no completed frames.')
    contact_sheet(renderable, destination)
