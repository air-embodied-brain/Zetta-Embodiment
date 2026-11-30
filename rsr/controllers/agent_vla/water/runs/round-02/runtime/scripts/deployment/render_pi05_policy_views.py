#!/usr/bin/env python3
"""Encode recorded public pi05 policy-camera frames into MP4 videos."""

import argparse
import json
import sqlite3
import subprocess
import shutil
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout", type=Path, required=True)
    parser.add_argument("--max-step", type=int, help="default: last recorded observation")
    parser.add_argument("--fps", type=float, default=20)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    rollout = args.rollout.resolve()
    output = (args.output_dir or rollout / "rollout_video").resolve()
    output.mkdir(parents=True, exist_ok=True)
    database = sqlite3.connect(
        f"file:{rollout}/private/gateway/journal.sqlite3?mode=ro", uri=True
    )
    rows = [json.loads(row[0]) for row in database.execute(
        "select payload from records where kind='ObservationPublished' order by sequence"
    )]
    database.close()
    if not rows:
        raise RuntimeError("no recorded policy camera observations")
    if args.max_step is None:
        args.max_step = max(row["step_index"] for row in rows)
    if args.fps <= 0 or not np.isfinite(args.fps):
        raise ValueError("fps must be finite and positive")
    frames = {row["step_index"]: row for row in rows if row["step_index"] <= args.max_step}
    expected = list(range(args.max_step + 1))
    if sorted(frames) != expected:
        raise RuntimeError(f"expected observation steps {expected[0]}..{expected[-1]}, got {sorted(frames)}")

    ffmpeg = os.environ.get("IMAGEIO_FFMPEG_EXE") or shutil.which("ffmpeg")
    if ffmpeg is None:
        try:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            # Simulator environments may share an encoder installed in another
            # Conda environment without sharing Python packages.
            candidates = sorted(Path(sys.prefix).parent.glob(
                "*/lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg*"))
            ffmpeg = next((str(p) for p in candidates if p.is_file() and os.access(p, os.X_OK)), None)
            if ffmpeg is None:
                raise RuntimeError("FFmpeg unavailable: install imageio-ffmpeg or set IMAGEIO_FFMPEG_EXE")
    image_root = rollout / "private/gateway/public/images"
    cameras = ("front_rgb", "left_rgb", "right_rgb")
    for camera in (*cameras, "three_view"):
        output_path = output / f"{camera}.mp4"
        encoder = subprocess.Popen([
            ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", "960x240" if camera == "three_view" else "320x240",
            "-r", str(args.fps), "-i", "-", "-an", "-c:v", "libx264",
            "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output_path),
        ], stdin=subprocess.PIPE)
        try:
            for step in expected:
                images = []
                for name in cameras if camera == "three_view" else (camera,):
                    reference = frames[step]["cameras"][name]
                    with Image.open(image_root / f"{reference['content_id']}.png") as image:
                        images.append(np.asarray(image.convert("RGB")))
                encoder.stdin.write(np.concatenate(images, axis=1).tobytes())
        finally:
            encoder.stdin.close()
            encoder.wait()
        if encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {camera}")

    report = {
        "rollout": str(rollout), "max_step": args.max_step,
        "frames": len(expected), "fps": args.fps, "resolution": [320, 240],
        "views": ["front_rgb", "left_rgb", "right_rgb"],
        "combined_video": "three_view.mp4",
    }
    (output / "policy_views_render.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
