#!/usr/bin/env python3
"""Calculate differential PRM evidence for an already recorded ARX episode."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from robots.arx.prm import run_offline_prm, score_recorded_episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gpu-assigned", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    scorer = score_recorded_episode if args.gpu_assigned else run_offline_prm
    artifact = scorer(args.episode, args.config)
    if not args.gpu_assigned:
        print(json.dumps(artifact))


if __name__ == "__main__":
    main()
