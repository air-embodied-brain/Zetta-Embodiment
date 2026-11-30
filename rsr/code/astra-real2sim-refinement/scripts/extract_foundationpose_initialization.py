#!/usr/bin/env python3
"""Extract the first usable FoundationPose observation for scene initialization.

The extractor intentionally does not skip to a later "good" frame: it scans in
file order and returns the first frame whose object has a valid 6-D pose.  The
result is a small, stable contract for scene generators (object pose, arm base
poses, and metric size evidence).
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path

def _valid(obj):
    return bool(obj and obj.get("valid") and obj.get("translation_valid")
                and obj.get("base_poses"))

def _from_jsonl(path, asset):
    with path.open() as f:
        for line in f:
            if not line.strip(): continue
            row=json.loads(line)
            # predictions contain the complete protocol; trajectory is a compact alternative
            for obj in row.get("objects", []):
                if obj.get("asset_id", asset) == asset and _valid(obj):
                    return row, obj
    return None, None

def extract(root: Path, asset: str | None = None):
    pose_dir=root/"poses"
    path=pose_dir/"predictions.jsonl"
    if not path.exists(): path=pose_dir/"trajectory.jsonl"
    if not path.exists(): raise FileNotFoundError(f"no poses JSONL under {pose_dir}")
    # infer asset from first object if omitted
    if asset is None:
        for line in path.open():
            for obj in json.loads(line).get("objects", []):
                asset=obj.get("asset_id"); break
            if asset: break
    row,obj=_from_jsonl(path,asset)
    if row is None: raise RuntimeError(f"no valid pose found for asset {asset!r}")
    out={"source": str(path), "asset_id": asset, "frame_index": row.get("frame_index"),
         "units": row.get("units", {"position":"m", "rotation":"rad", "quaternion":"wxyz"}),
         "object_frame": obj.get("object_frame"), "object_pose": {
             "position_m": obj["base_poses"].get("left_r5_base_link",{}).get("translation_m"),
             "rpy_rad": obj["base_poses"].get("left_r5_base_link",{}).get("rpy_rad"),
         }, "base_poses": obj["base_poses"]}
    # The reported origin includes the support contact estimate; expose its z as
    # a table-height proxy for scene initialization. Plane fitting can refine it.
    out["table_height_m"] = out["object_pose"]["position_m"][2]
    # Geometry evidence is the metric span measured in the first camera observation.
    q=(row.get("per_camera") or [])
    for cam in q:
        quality=(cam.get("observation") or {}).get("quality") or {}
        bind=quality.get("metric_instance_binding") or (quality.get("binding_candidates") or [None])[0]
        if bind and bind.get("accepted"):
            out["object_size"]={"observed_principal_spans_m":bind.get("observed_principal_spans_m"),
                                 "model_principal_spans_m":bind.get("model_principal_spans_m"),
                                 "source_camera":cam.get("camera")}; break
    return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("root", type=Path); ap.add_argument("-o","--output",type=Path)
    ap.add_argument("--asset", help="asset id (defaults to first asset)"); a=ap.parse_args()
    result=extract(a.root,a.asset)
    text=json.dumps(result,indent=2)+"\n"
    if a.output: a.output.write_text(text)
    else: print(text,end="")
if __name__ == "__main__": main()
