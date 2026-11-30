#!/usr/bin/env python3
"""Normalize chenfu-lift Pen episodes for the real2sim generation contract.

The source media stays in place; the normalized tree uses relative symlinks.
"""
from __future__ import annotations
import argparse, json, os, shutil
from pathlib import Path

CAMERAS = ("head", "left_wrist", "right_wrist")

def lines(path):
    with path.open() as f:
        return [json.loads(x) for x in f if x.strip()]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    src = args.source.resolve(); out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    episodes = []
    for ep in sorted(src.glob("episode*")):
        if not ep.is_dir(): continue
        manifest = json.loads((ep/"manifest.json").read_text())
        eid = int(manifest["episode_index"])
        dst = out / f"episode_{eid:03d}"; dst.mkdir(exist_ok=True)
        # Keep large source media deduplicated while presenting stable paths.
        for name in ("states.jsonl", "events.jsonl", "manifest.json"):
            link = dst/name
            if not link.exists(): link.symlink_to(ep/name)
        for cam in CAMERAS:
            cd = dst/"cameras"/cam; cd.mkdir(parents=True, exist_ok=True)
            for name in ("frames.jsonl", "videos.jsonl"):
                p = ep/"cameras"/cam/name; link = cd/name
                if not link.exists(): link.symlink_to(p)
            for p in sorted((ep/"cameras"/cam).glob("*.mp4")):
                link=cd/p.name
                if not link.exists(): link.symlink_to(p)
            for p in sorted((ep/"cameras"/cam).glob("*.tar")):
                link=cd/p.name
                if not link.exists(): link.symlink_to(p)
        videos = {cam: lines(ep/"cameras"/cam/"videos.jsonl") for cam in CAMERAS}
        states = lines(ep/"states.jsonl"); events = lines(ep/"events.jsonl")
        norm = {
            "episode": eid, "source_episode": str(ep), "task": "put a pen into the pen rack",
            "objects_to_model": ["table", "book", "pens", "pen rack"],
            "ignore_background": True, "source_schema": manifest["schema"],
            "duration_s": manifest.get("duration_s"), "states_hz": 50,
            "cameras": {cam: {"segments": len(videos[cam]), "frames": sum(x["frames"] for x in videos[cam]),
                              "width": videos[cam][0]["width"], "height": videos[cam][0]["height"], "fps": videos[cam][0]["time_base"][1]/videos[cam][0]["time_base"][0]}
                        for cam in CAMERAS},
            "has_depth": True, "has_robot_state": bool(states), "has_demonstration_events": bool(events),
            "limitations": ["camera_to_robot_extrinsics are absent", "gripper values are SDK positions, not jaw width", "RGB is lossy H.264 and cameras are asynchronously timestamped"],
            "generation_note": "Use host timestamps for alignment; model only table, book, pens, pen rack; background may be approximated."
        }
        (dst/"generation.json").write_text(json.dumps(norm, indent=2)+"\n")
        episodes.append(norm)
    index={"schema":"real2sim-pen-v1","task":"put a pen into the rack","source":str(src),"episodes":episodes}
    (out/"manifest.json").write_text(json.dumps(index, indent=2)+"\n")
    print(json.dumps({"output":str(out),"episodes":len(episodes),"media_deduplicated":True}, indent=2))

if __name__ == "__main__": main()
