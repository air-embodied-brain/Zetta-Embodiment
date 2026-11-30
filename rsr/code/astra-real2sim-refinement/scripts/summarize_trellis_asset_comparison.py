"""Validate all generated GLBs and create a labeled visual comparison sheet."""
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import trimesh


NAMES = ("kettle", "cup", "charger", "multimeter", "pen")
VARIANTS = ("trellis1", "trellis2-512", "trellis2-1024", "trellis2-1536")
ROOT = Path("runs/trellis-assets")
CELL = 312
HEADER = 30


def main():
    sheet = Image.new("RGB", (CELL * 5, (CELL + HEADER) * 5), "#eeeeee")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    records = []
    for row, name in enumerate(NAMES):
        y = row * (CELL + HEADER)
        source = Image.open(ROOT / "input" / name / "object_rgba.png").convert("RGBA")
        backdrop = Image.new("RGBA", source.size, "#333333")
        backdrop.alpha_composite(source)
        source = backdrop.convert("RGB")
        source.thumbnail((CELL, CELL), Image.Resampling.LANCZOS)
        sheet.paste(source, ((CELL - source.width) // 2, y + HEADER + (CELL - source.height) // 2))
        draw.text((10, y + 4), f"{name}: input", font=font, fill="black")
        for column, variant in enumerate(VARIANTS, 1):
            path = ROOT / "output" / name / variant
            manifest = json.loads((path / "mesh_manifest.json").read_text())
            mesh = trimesh.load(path / "mesh.glb", force="mesh")
            material = mesh.visual.material
            assert len(mesh.vertices) == manifest["vertices"]
            assert len(mesh.faces) == manifest["faces"]
            assert mesh.visual.uv is not None and material.baseColorTexture is not None
            preview = Image.open(path / "preview.png").convert("RGB")
            preview = preview.resize((CELL, CELL), Image.Resampling.LANCZOS)
            sheet.paste(preview, (column * CELL, y + HEADER))
            draw.text((column * CELL + 10, y + 4), variant, font=font, fill="black")
            records.append(dict(name=name, variant=variant, vertices=len(mesh.vertices),
                                faces=len(mesh.faces), texture_width=material.baseColorTexture.width,
                                texture_height=material.baseColorTexture.height,
                                glb=str((path / "mesh.glb").resolve())))
    sheet.save(ROOT / "comparison.jpg", quality=92)
    with (ROOT / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    print(f"Validated {len(records)} textured GLBs; comparison at {ROOT / 'comparison.jpg'}")


if __name__ == "__main__":
    main()
