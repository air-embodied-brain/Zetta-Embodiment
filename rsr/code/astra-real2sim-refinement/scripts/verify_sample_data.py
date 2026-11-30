"""Check the bundled real episode; optionally compare it to the original data."""

import argparse
import hashlib
import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "data/PickUpTestTube"
VIEWS = ("front", "left", "right")
DATA_FILE = "data/chunk-000/file-000.parquet"
EPISODE_FILE = "meta/episodes/chunk-000/file-000.parquet"
VIDEO_FILES = {view: f"videos/observation.images.{view}_rgb/chunk-000/file-000.mp4" for view in VIEWS}
PAYLOAD = {"meta/info.json", "meta/tasks.parquet", DATA_FILE, EPISODE_FILE, *VIDEO_FILES.values()}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(root, source=None):
    manifest = read_json(root / "provenance.json")
    check(set(manifest["files"]) == PAYLOAD, "Unexpected sample file list")
    for name, record in manifest["files"].items():
        path = root / name
        check(path.stat().st_size == record["bytes"], f"Size mismatch: {name}")
        check(sha256(path) == record["sha256"], f"SHA256 mismatch: {name}")

    info = read_json(root / "meta/info.json")
    episodes = pq.read_table(root / EPISODE_FILE)
    tasks = pq.read_table(root / "meta/tasks.parquet")
    data = pq.read_table(root / DATA_FILE)
    count, fps = int(manifest["frame_count"]), float(manifest["fps"])
    check(count == 300 and fps == 30 and manifest["source_episode"] == 0, "Unexpected sample episode")
    check(manifest["duration_seconds"] == count / fps, "Incorrect manifest duration")
    check(info["total_episodes"] == episodes.num_rows == 1, "Expected one episode")
    check(info["total_tasks"] == tasks.num_rows == 1, "Expected one task")
    check(info["total_frames"] == data.num_rows == count and info["fps"] == fps, "Incorrect frame metadata")
    check(info["splits"] == {"train": "0:1"}, "Incorrect sample split")
    check(data["episode_index"].to_pylist() == [0] * count, "Unexpected episode rows")
    check(data["task_index"].to_pylist() == [0] * count, "Unexpected task rows")
    check(tasks["task_index"].to_pylist() == [0], "Task index cannot be resolved")
    for column in ("frame_index", "index"):
        check(data[column].to_pylist() == list(range(count)), f"Invalid {column}")
    check(np.allclose(data["timestamp"].to_numpy(), np.arange(count) / fps, atol=1e-6, rtol=0),
          "Dataset timestamps do not match the video clock")
    for column, width in [("observation.state", 14), ("action", 14),
                          ("observation.source_time", 2), ("observation.receive_time", 2)]:
        values = np.array(data[column].to_pylist())
        check(values.shape == (count, width) and np.isfinite(values).all(), f"Invalid {column}")
    episode = episodes.to_pylist()[0]
    check(episode["episode_index"] == 0 and episode["length"] == count, "Invalid episode metadata")
    check(episode["dataset_from_index"] == 0 and episode["dataset_to_index"] == count, "Incorrect frame range")
    check(episode["data/chunk_index"] == episode["data/file_index"] == 0, "Incorrect data routing")
    if source:
        original = pq.read_table(source / DATA_FILE, filters=[("episode_index", "=", 0)])
        original = original.sort_by([("frame_index", "ascending")])
        check(data.equals(original), "Frame table differs from the original episode")
        original_episode = pq.read_table(source / EPISODE_FILE, filters=[("episode_index", "=", 0)])
        check(episodes.equals(original_episode.select(episodes.column_names)), "Episode routing changed")
        check(tasks.equals(pq.read_table(source / "meta/tasks.parquet")), "Task description changed")

    report = {"episode": 0, "rows": count, "fps": fps, "source_compared": bool(source), "videos": {}}
    for view, name in VIDEO_FILES.items():
        key = f"observation.images.{view}_rgb"
        prefix = f"videos/{key}/"
        check(episode[prefix + "chunk_index"] == episode[prefix + "file_index"] == 0, "Incorrect video routing")
        check(episode[prefix + "from_timestamp"] == 0 and episode[prefix + "to_timestamp"] == count / fps,
              "Incorrect video interval")
        check(info["features"][key]["shape"] == [240, 320, 3], "Incorrect image feature shape")
        original_media = av.open(str(source / name)) if source else None
        try:
            original_frames = original_media.decode(video=0) if original_media else None
            seen = 0
            with av.open(str(root / name)) as media:
                stream = media.streams.video[0]
                check(stream.codec_context.name == "h264" and stream.codec_context.format.name == "yuv420p",
                      f"Unexpected video codec: {view}")
                check(float(stream.average_rate) == fps, f"Incorrect video frame rate: {view}")
                for index, frame in enumerate(media.decode(video=0)):
                    check((frame.width, frame.height) == (320, 240), f"Incorrect dimensions: {view}")
                    check(frame.pts is not None and abs(float(frame.pts * frame.time_base) - index / fps) < 1e-5,
                          f"Incorrect frame timestamp: {view}/{index}")
                    pixels = frame.to_ndarray(format="rgb24")
                    check(pixels.std() > 1, f"Blank frame: {view}/{index}")
                    if original_frames is not None:
                        expected = next(original_frames).to_ndarray(format="rgb24")
                        check(np.array_equal(pixels, expected), f"RGB differs from source: {view}/{index}")
                    seen += 1
            check(seen == count, f"Incorrect decoded frame count: {view}")
            report["videos"][view] = {"frames": seen, "width": 320, "height": 240}
        finally:
            if original_media:
                original_media.close()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--source", type=Path, help="Optional original PickUpTestTube dataset for exact comparison")
    args = parser.parse_args()
    print(json.dumps(verify(args.input, args.source), indent=2))
