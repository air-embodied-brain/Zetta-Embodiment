#!/usr/bin/env python3
"""Opt-in physical LIFT replay. Run with Isaac Sim 5.1's Python."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True, help='Generated native scene with isaacsim.json')
    parser.add_argument('--episode', type=Path, required=True, help='Raw episode containing states.jsonl and cameras/')
    parser.add_argument('--output', type=Path, required=True, help='New directory outside the source bundle')
    parser.add_argument('--calibration', type=Path, default=ROOT/'robot/lift_camera_baseline_v1.json')
    parser.add_argument('--urdf', type=Path, default=ROOT/'local_assets/lift/lift.urdf')
    parser.add_argument('--settings', type=Path, default=ROOT/'configs/lift.physical-replay.json')
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--duration', type=float, help='Smoke test only; never complete-episode acceptance')
    parser.add_argument('--diagnostic', action='store_true', help='Isolated no-contact/no-gravity joint hold and axis tests; NOT an accepted replay')
    parser.add_argument('--diagnostic-contacts', choices=('none', 'self', 'environment', 'all'), default='none')
    parser.add_argument('--diagnostic-gravity', action='store_true')
    parser.add_argument('--diagnostic-hold-only', action='store_true')
    parser.add_argument('--diagnostic-disable-prim', action='append', default=[], help='Diagnostic-only collision subtree exclusion')
    args = parser.parse_args()
    if args.duration is not None and args.duration <= 0:
        parser.error('--duration must be positive')
    from modeling_agent.isaac_replay.runner import run
    run(args)


if __name__ == '__main__':
    main()
