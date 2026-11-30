"""Optional six-view comparison tool with explicit missing-simulation panels."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path


def compose(source, destination, *, title="Episode comparison", allow_missing_sim=False):
    import av
    import cv2
    import imageio_ffmpeg
    import numpy as np

    source, destination = Path(source).resolve(), Path(destination).resolve()
    paths = [source / kind / (view + ".mp4") for kind in ("real_rgb", "sim_rgb")
             for view in ("front", "left", "right")]
    if destination.suffix.lower() != ".mp4" or destination in paths:
        raise ValueError("Output must be a separate .mp4 file")
    for index, path in enumerate(paths):
        if not path.is_file() and (index < 3 or not allow_missing_sim):
            raise FileNotFoundError(path)
    size = (960, 564)
    temporary = destination.with_name(destination.stem + ".pending.mp4")
    destination.parent.mkdir(parents=True, exist_ok=True)
    frames = 0
    missing = [str(path.relative_to(source)) for path in paths if not path.exists()]
    try:
        with ExitStack() as stack:
            media = [stack.enter_context(av.open(str(path))) if path.is_file() else None for path in paths]
            fps = media[0].streams.video[0].average_rate
            if not fps or any(item and item.streams.video[0].average_rate != fps for item in media):
                raise ValueError("All available videos must have the same positive frame rate")
            readers = [iter(item.decode(video=0)) if item else None for item in media]
            writer = imageio_ffmpeg.write_frames(str(temporary), size, fps=float(fps), codec="libx264",
                pix_fmt_in="rgb24", pix_fmt_out="yuv420p", macro_block_size=1, ffmpeg_log_level="error",
                output_params=["-crf", "18", "-preset", "fast", "-movflags", "+faststart"])
            writer.send(None)
            try:
                while True:
                    decoded = [next(reader, None) if reader is not None else None for reader in readers]
                    exhausted = [frame is None for frame, reader in zip(decoded, readers) if reader is not None]
                    if all(exhausted):
                        break
                    if any(exhausted):
                        raise ValueError("Input frame counts differ; refusing to truncate the comparison")
                    canvas = np.full((size[1], size[0], 3), 22, dtype=np.uint8)
                    header = f"{title} | frame {frames} | {frames / float(fps):.2f}s"
                    cv2.putText(canvas, header[:110], (10, 22), cv2.FONT_HERSHEY_SIMPLEX, .5, (240, 240, 240), 1, cv2.LINE_AA)
                    for index, frame in enumerate(decoded):
                        x, y = (index % 3) * 320, 28 + (index // 3) * 268
                        label = ("REAL" if index < 3 else "SIM") + " / " + ("front", "left", "right")[index % 3]
                        cv2.putText(canvas, label, (x + 10, y + 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (220, 220, 220), 1)
                        if frame is None:
                            cv2.putText(canvas, "MISSING SIMULATION", (x + 24, y + 140), cv2.FONT_HERSHEY_SIMPLEX, .55, (240, 180, 80), 1)
                            continue
                        if frame.pts is None or abs(float(frame.pts * frame.time_base) - frames / float(fps)) > 1e-3:
                            raise ValueError(f"Input timestamps are not aligned at frame {frames}: {paths[index]}")
                        rgb = frame.to_ndarray(format="rgb24")
                        scale = min(320 / frame.width, 240 / frame.height)
                        width, height = max(1, round(frame.width * scale)), max(1, round(frame.height * scale))
                        panel = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
                        left, top = x + (320 - width) // 2, y + 28 + (240 - height) // 2
                        canvas[top:top + height, left:left + width] = panel
                    writer.send(canvas)
                    frames += 1
            finally:
                writer.close()
        if not frames:
            raise ValueError("Input video has no frames")
        count = 0
        with av.open(str(temporary)) as output:
            for frame in output.decode(video=0):
                assert (frame.width, frame.height) == size and frame.format.name == "yuv420p"
                count += 1
        if count != frames:
            raise ValueError("Encoded output frame count mismatch")
        temporary.replace(destination)
        report = {"frames": frames, "fps": float(fps), "width": size[0], "height": size[1],
                  "pixel_format": "yuv420p", "missing_simulation": missing, "verified": True}
        destination.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Create a synchronized real/sim six-view comparison")
    parser.add_argument("--source-artifacts", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--title", default="Episode comparison", help="ASCII video heading")
    parser.add_argument("--allow-missing-sim", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(compose(args.source_artifacts, args.output, title=args.title,
                             allow_missing_sim=args.allow_missing_sim), indent=2))
    return 0
