#!/usr/bin/env python3
"""Backfill PRM evidence for all recorded ARX attempts with one model load."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from robots.arx.prm import _judge, load_config, score_recorded_episode
from robots.arx.prm_gpu import gpu_lease


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--timeout-s", type=int, default=86400)
    args = parser.parse_args()
    root = args.campaign_root.resolve()
    state = root / "state" if (root / "state").is_dir() else root
    attempts = sorted({p.parent for p in state.rglob("visual-timestep-manifest.json")
                       if p.parent.name.startswith("attempt-")})
    if not attempts:
        raise SystemExit(f"no recorded attempts below {state}")
    config = load_config(args.config.resolve())
    deadline = time.monotonic() + args.timeout_s
    with gpu_lease(config, deadline) as devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(gpu["index"] for gpu in devices)
        judge = _judge(config)
        for index, attempt in enumerate(attempts, 1):
            if (attempt / "prm_scores.json").exists():
                print(f"[{index}/{len(attempts)}] cached {attempt}", flush=True)
                score_recorded_episode(attempt, args.config, judge=judge)
                continue
            print(f"[{index}/{len(attempts)}] scoring {attempt}", flush=True)
            score_recorded_episode(attempt, args.config, judge=judge)
    print(json.dumps({"attempts": len(attempts), "status": "complete"}))


if __name__ == "__main__":
    main()
