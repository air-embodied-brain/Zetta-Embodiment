"""Capture a calibrated RGB preview of an Env-agent simulation variant."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import json


def capture_preview(episode: Path, output: Path, *, camera: str = "front_rgb") -> Path:
    """Start the isolated Isaac scene, capture one RGB frame, and close it."""
    agentic_root = Path("/opt/zetta-rsr/code/Agentic-Embodied")
    if str(agentic_root) not in sys.path:
        sys.path.insert(0, str(agentic_root))
    from export import ManipulationSession

    output.parent.mkdir(parents=True, exist_ok=True)
    with ManipulationSession(episode, headless=True) as session:
        observation = session.observe()
        from services.arx.geometry import CameraGeometry
        geometry = CameraGeometry(session, output.parent).capture(observation)
        output.with_suffix('.geometry.json').write_text(json.dumps(geometry))
        image = observation["rgb"][camera]
        success, encoded = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        if not success:
            raise RuntimeError("OpenCV could not encode Env-agent scene preview")
        output.write_bytes(encoded.tobytes())
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--camera", default="front_rgb", choices=("front_rgb", "left_rgb", "right_rgb"))
    args = parser.parse_args()
    capture_preview(args.episode, args.output, camera=args.camera)


if __name__ == "__main__":
    main()
