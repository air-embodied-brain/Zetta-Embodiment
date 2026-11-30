"""Extract reproducible synchronized RGB triplets and action rows for review."""
import argparse, hashlib, json
from pathlib import Path
import cv2
import numpy as np
import pyarrow.parquet as pq

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--episodes", type=int, nargs="+", default=[0, 3, 6])
    p.add_argument("--stride", type=int, default=6)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    info = json.loads((a.dataset / "meta/info.json").read_text())
    fps = float(info["fps"])
    rows = pq.read_table(a.dataset / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    manifest = {"schema_version": 1, "dataset": str(a.dataset.resolve()), "source_fps": fps,
                "sample_stride": a.stride, "playback_fps": fps/a.stride,
                "views": ["front", "left", "right"], "episodes": []}
    for eid in a.episodes:
        row = next(x for x in rows if x["episode_index"] == eid)
        indices = list(range(0, row["length"], a.stride))
        ep = a.output / f"episode_{eid:06d}"
        ep.mkdir(exist_ok=True)
        table = pq.read_table(a.dataset / f"data/chunk-{row['data/chunk_index']:03d}/file-{row['data/file_index']:03d}.parquet")
        data = table.slice(row["dataset_from_index"], row["length"]).to_pylist()
        assert len(data) == row["length"] and all(x["episode_index"] == eid for x in data)
        item = {"episode_id": eid, "task": row["tasks"], "length": row["length"],
                "frame_indices": indices, "times_seconds": [i/fps for i in indices], "videos": {},
                "source_time_available": "observation.source_time" in table.column_names,
                "synchronization": "dataset frame index; per-camera source timestamps retained when present"}
        for view in manifest["views"]:
            key = f"videos/observation.images.{view}_rgb"
            video = a.dataset / f"videos/observation.images.{view}_rgb/chunk-{row[key+'/chunk_index']:03d}/file-{row[key+'/file_index']:03d}.mp4"
            cap = cv2.VideoCapture(str(video))
            assert cap.isOpened()
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            assert abs(video_fps-fps) < 1e-3
            offset = round(row[key+"/from_timestamp"]*fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, offset)
            item["videos"][view] = {"path": str(video.resolve()), "sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
                                    "offset_frame": offset, "offset_seconds": row[key+"/from_timestamp"],
                                    "fps": video_fps}
            dest = ep / view
            dest.mkdir(exist_ok=True)
            for i in range(row["length"]):
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f"Decode failed episode={eid}, view={view}, frame={i}")
                if i % a.stride == 0:
                    assert cv2.imwrite(str(dest/f"{i:06d}.png"), frame)
            cap.release()
        arrays = {"frame_index": np.array(indices), "timestamp": np.array([data[i]["timestamp"] for i in indices]),
                  "action": np.asarray([data[i]["action"] for i in indices]),
                  "state": np.asarray([data[i]["observation.state"] for i in indices])}
        for key in ["observation.source_time", "observation.receive_time"]:
            if key in table.column_names:
                arrays[key.replace(".", "_")] = np.asarray([data[i][key] for i in indices])
        np.savez_compressed(ep/"actions.npz", **arrays)
        (ep/"metadata.json").write_text(json.dumps(item, indent=2))
        manifest["episodes"].append(item)
        print(f"episode={eid} frames={len(indices)} seconds={row['length']/fps:.2f} task={row['tasks']}", flush=True)
    (a.output/"manifest.json").write_text(json.dumps(manifest, indent=2))
if __name__ == "__main__":
    main()
