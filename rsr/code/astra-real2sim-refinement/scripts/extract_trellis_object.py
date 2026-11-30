"""Extract a traceable object crop from a source video for downstream masking."""
import argparse
import json
from pathlib import Path
import cv2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--bbox", type=int, nargs=4, required=True, metavar=("X0", "Y0", "X1", "Y1"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cap = cv2.VideoCapture(str(args.video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = cap.read()
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not ok:
        raise ValueError("Cannot decode requested frame")
    x0, y0, x1, y1 = args.bbox
    if not (0 <= x0 < x1 <= frame.shape[1] and 0 <= y0 < y1 <= frame.shape[0]):
        raise ValueError("Bounding box outside image")
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output / "source_frame.png"), frame)
    crop = frame[y0:y1, x0:x1]
    cv2.imwrite(str(args.output / "crop.png"), crop)
    (args.output / "crop_manifest.json").write_text(json.dumps(dict(
        video=str(args.video.resolve()), frame=args.frame, fps=fps,
        time_seconds=args.frame / fps, bbox_xyxy=args.bbox), indent=2) + "\n")


if __name__ == "__main__":
    main()
