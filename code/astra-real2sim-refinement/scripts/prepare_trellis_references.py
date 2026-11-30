"""Crop and mask the five assets/ reference objects for image-to-mesh tests."""
from pathlib import Path

from PIL import Image, ImageOps
from rembg import remove


# Bounds are fractions of each EXIF-oriented image: left, top, right, bottom.
BOUNDS = {
    "kettle": (0.16, 0.36, 0.77, 0.74),
    "cup": (0.10, 0.16, 0.87, 0.90),
    "charger": (0.31, 0.25, 0.83, 0.82),
    "multimeter": (0.18, 0.23, 0.82, 0.84),
    "pen": (0.18, 0.24, 0.82, 0.78),
}


def main():
    output_root = Path("runs/trellis-assets/input")
    for name, bounds in BOUNDS.items():
        image = ImageOps.exif_transpose(Image.open(Path("assets") / f"{name}.jpg"))
        width, height = image.size
        box = (round(bounds[0] * width), round(bounds[1] * height),
               round(bounds[2] * width), round(bounds[3] * height))
        crop = image.crop(box).convert("RGB")
        crop.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        output = output_root / name
        output.mkdir(parents=True, exist_ok=True)
        crop.save(output / "crop.jpg", quality=95)
        rgba = remove(crop).convert("RGBA")
        rgba.save(output / "object_rgba.png")
        print(f"{name}: source={image.size}, box={box}, crop={crop.size}", flush=True)


if __name__ == "__main__":
    main()
