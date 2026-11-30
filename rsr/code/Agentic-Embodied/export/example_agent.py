"""Minimal external manipulation function using the standalone interface."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from export import ManipulationSession


def inspect_and_hold(session):
    observation = session.observe()
    session.step(session._last_command.copy())
    return observation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", type=Path, required=True)
    args = parser.parse_args()
    with ManipulationSession(args.episode) as session:
        observation = inspect_and_hold(session)
        print({"cameras": list(observation["rgb"]),
               "rgb_shapes": {k: v.shape for k, v in observation["rgb"].items()},
               "depth_shapes": {k: v.shape for k, v in observation["depth_m"].items()},
               "evaluation": session.evaluate()})


if __name__ == "__main__":
    main()
