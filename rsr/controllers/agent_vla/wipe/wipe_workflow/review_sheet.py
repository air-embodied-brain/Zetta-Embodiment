"""Build a compact visual review of every stage in a matched arm."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("evidence",type=Path)
    ns=args.parse_args()
    for arm in ("pure","rule"):
        sheets=sorted((ns.evidence/arm/"sheets").glob("*.jpg"))
        if not sheets:
            raise FileNotFoundError(f"no reference sheets for {arm}")
        canvas=Image.new("RGB",(900, ((len(sheets)+1)//2)*250),"#1c232b")
        labels=ImageDraw.Draw(canvas)
        for i,sheet in enumerate(sheets):
            with Image.open(sheet) as image:
                start=image.crop((0,0,270,350))
                final=image.crop((image.width-270,0,image.width,350))
            start.thumbnail((218,226))
            final.thumbnail((218,226))
            x=(i%2)*450
            y=(i//2)*250
            labels.text((x+3,y+2),f"{sheet.stem} · {arm}",fill="white")
            canvas.paste(start,(x+3,y+17))
            canvas.paste(final,(x+224,y+17))
        canvas.save(ns.evidence/f"{arm}-review-sheet.jpg",quality=86)


if __name__=="__main__":
    main()
