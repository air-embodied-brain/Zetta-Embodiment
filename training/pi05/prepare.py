"""Validate ARX LeRobot v3 and cache three synchronized RGB views for training."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shutil
import tempfile

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from robots.arx.pi05.processing import CAMERAS, letterbox_rgb

FPS = 20
HORIZON = 50
STATE_DIM = 17
ACTION_DIM = 16
ACTION_SEMANTICS = "next_measured_eef_sdk_20hz"
STATE_MIN_SPAN = np.array([.02] * 6 + [.1] + [.02] * 6 + [.1, .02, .02, .1])
ACTION_MIN_SPAN = np.tile([.01] * 3 + [.02] * 4 + [.1], 2)
ACTION_TIMES = ("source.host_monotonic_ns", "source.action_monotonic_ns")


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def deployment_tasks(records):
    tasks = {}
    for record in records:
        if not record["train_windows"]:
            continue
        task, prompt = record["task"], record["instruction"]
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", task) or task == "custom" or not 1 <= len(prompt) <= 300:
            raise ValueError(f"invalid deployment task ID or instruction: {task!r}")
        entry = tasks.setdefault(task, {"id": task, "prompt": prompt})
        if entry["prompt"] != prompt:
            raise ValueError(f"conflicting instructions for {task}")
        for key in ("label", "active_arms"):
            if key not in record:
                continue
            value = record[key]
            if key == "label" and (not isinstance(value, str) or not 1 <= len(value.strip()) <= 100):
                raise ValueError(f"invalid label for {task}")
            if key == "active_arms":
                if not isinstance(value, list) or value not in (["left"], ["right"], ["left", "right"], ["right", "left"]):
                    raise ValueError(f"invalid active arms for {task}")
                value = sorted(value)
            if key in entry and entry[key] != value:
                raise ValueError(f"conflicting {key} for {task}")
            entry[key] = value
    if not 1 <= len(tasks) <= 64:
        raise ValueError("expected 1–64 distinct training tasks")
    return list(tasks.values())


def read_dataset(root):
    info = json.loads((root / "meta/info.json").read_text())
    if info["codebase_version"] != "v3.0" or info["fps"] != FPS:
        raise ValueError(f"{root}: expected LeRobot v3.0 at {FPS} Hz")
    features = info["features"]
    if features["observation.state"]["shape"] != [STATE_DIM] or features["action"]["shape"] != [ACTION_DIM]:
        raise ValueError(f"{root}: expected 17 state and 16 action dimensions")
    for camera in CAMERAS:
        if features[f"observation.images.{camera}"]["dtype"] != "video":
            raise ValueError(f"{root}: expected a video feature for {camera}")

    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise ValueError(f"{root}: no frame parquet files")
    required = {"index", "episode_index", "frame_index", "timestamp", "observation.state", "action"}
    optional = {"quality.valid", *ACTION_TIMES}
    available = set(pq.read_schema(files[0]).names)
    if not required <= available or len(available.intersection(ACTION_TIMES)) == 1:
        raise ValueError(f"{root}: missing frame columns or an incomplete action timestamp pair")
    columns = sorted(required | (available & optional))
    table = pa.concat_tables([pq.read_table(path, columns=columns) for path in files]).sort_by("index")
    if not np.array_equal(table["index"].to_numpy(), np.arange(info["total_frames"])):
        raise ValueError(f"{root}: expected unique contiguous frame indices")

    metadata = sorted((root / "meta/episodes").rglob("*.parquet"))
    if not metadata:
        raise ValueError(f"{root}: no episode parquet files")
    episodes = pa.concat_tables([pq.read_table(path) for path in metadata]).to_pylist()
    episodes.sort(key=lambda episode: episode["dataset_from_index"])
    if len(episodes) != info["total_episodes"] or len({ep["episode_index"] for ep in episodes}) != len(episodes):
        raise ValueError(f"{root}: episode metadata count or IDs are inconsistent")
    return info, table, episodes


def episode_windows(valid, ranges):
    """Return starts and valid lengths without crossing any range boundary."""
    limit = len(valid)
    previous = 0
    for start, end in ranges:
        if not 0 <= previous <= start < end <= limit:
            raise ValueError("valid_training_ranges must be sorted disjoint half-open intervals")
        previous = end
        padded = np.r_[False, valid[start:end], False].astype(np.int8)
        edges = np.flatnonzero(np.diff(padded))
        for lo, hi in edges.reshape(-1, 2):
            offsets = np.arange(lo + start, hi + start)
            yield offsets, np.minimum(HORIZON, hi + start - offsets)


def scalar_column(table, name, dtype, *, default=None):
    """Accept Arrow scalars and the one-element arrays emitted by LeRobot."""
    column = table[name]
    if pa.types.is_list(column.type) or pa.types.is_large_list(column.type) or pa.types.is_fixed_size_list(column.type):
        values = column.to_pylist()
        if any(row is not None and len(row) != 1 for row in values):
            raise ValueError(f"{name}: expected scalars or single-element arrays")
        values = [row[0] if row is not None else None for row in values]
    else:
        values = column.to_pylist()
    if default is None and any(value is None for value in values):
        raise ValueError(f"{name}: missing scalar")
    return np.asarray([default if value is None else value for value in values], dtype=dtype)


def decode_camera(destination, total, assignments):
    """Decode once into a local array in frame-index order."""
    images = np.lib.format.open_memmap(destination, mode="w+", dtype=np.uint8, shape=(total, 224, 224, 3))
    for path, intervals in assignments.items():
        intervals.sort()
        if any(start + stop - lo > next_start for (start, lo, stop), (next_start, _, _) in zip(intervals, intervals[1:])):
            raise ValueError(f"{path}: overlapping episode video intervals")
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.thread_count = 1
            segments = iter(intervals)
            start, lo, stop = next(segments)
            count = 0
            for number, frame in enumerate(container.decode(stream)):
                if abs(float(frame.pts * frame.time_base) * FPS - number) > .01:
                    raise ValueError(f"{path}: unexpected frame timestamp at frame {number}")
                if number >= start:
                    images[lo + count] = letterbox_rgb(frame.to_ndarray(format="rgb24"))
                    count += 1
                    if lo + count == stop:
                        segment = next(segments, None)
                        if segment is None:
                            break
                        start, lo, stop = segment
                        count = 0
            else:
                raise ValueError(f"{path}: video is shorter than its episode metadata")
    images.flush()


def prepare_source(source, dst, root):
    dataset = (root / source["dataset"]).resolve(strict=True)
    task, instruction = source["task"].strip(), source["instruction"].strip()
    if not task or not instruction:
        raise ValueError("task and instruction must be nonempty strings")
    info, table, episodes = read_dataset(dataset)
    all_ids = {ep["episode_index"] for ep in episodes}
    val = set(source["validation_episodes"])
    train = set(source.get("train_episodes", all_ids - val))
    if train & val or not (train | val) or (train | val) - all_ids:
        raise ValueError(f"{dataset}: train/validation IDs must be disjoint and exist")

    ranges = {}
    sidecar = source.get("episode_ranges")
    if sidecar is not None or (dataset / "episode_ranges.json").is_file():
        range_path = (root / sidecar) if sidecar is not None else (dataset / "episode_ranges.json")
        entries = json.loads(range_path.read_text())["episodes"]
        for entry in entries:
            episode_id = entry["episode_index"]
            if episode_id in ranges:
                raise ValueError(f"{range_path}: duplicate episode {episode_id}")
            ranges[episode_id] = entry["valid_training_ranges"]
        if (train | val) - ranges.keys():
            raise ValueError(f"{range_path}: missing selected episodes")

    state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    total = len(state)
    ids = table["episode_index"].to_numpy()
    frame_indices = table["frame_index"].to_numpy()
    timestamps = table["timestamp"].to_numpy()
    quality = (scalar_column(table, "quality.valid", bool, default=False)
               if "quality.valid" in table.column_names else np.ones(total, bool))
    delays = None
    if ACTION_TIMES[0] in table.column_names:
        observed = scalar_column(table, ACTION_TIMES[0], np.int64, default=-1)
        acted = scalar_column(table, ACTION_TIMES[1], np.int64, default=-1)
        delays = np.where((observed >= 0) & (acted >= 0), acted - observed, -1)

    assignments = {camera: defaultdict(list) for camera in CAMERAS}
    windows = {"train": [], "val": []}
    previous = 0
    for ep in episodes:
        eid = ep["episode_index"]
        lo, hi = ep["dataset_from_index"], ep["dataset_to_index"]
        length = hi - lo
        if not (lo == previous < hi <= total and length == ep["length"] and np.all(ids[lo:hi] == eid)):
            raise ValueError(f"{dataset}: inconsistent frame extent for episode {eid}")
        previous = hi
        if eid not in train and eid not in val:
            continue
        if not np.array_equal(frame_indices[lo:hi], np.arange(length)) or not np.allclose(
                timestamps[lo:hi], np.arange(length) / FPS, atol=1e-4, rtol=0):
            raise ValueError(f"{dataset}: episode {eid} is not a continuous {FPS} Hz sequence")
        valid = quality[lo:hi].copy()
        # No next state exists inside the episode for its final observation.
        valid[-1] = False
        split = "train" if eid in train else "val"
        for offsets, lengths in episode_windows(valid, ranges.get(eid, [(0, length)])):
            windows[split].append(np.column_stack((offsets + lo, lengths)))
        for camera, videos in assignments.items():
            key = f"observation.images.{camera}"
            field = f"videos/{key}"
            start = ep[f"{field}/from_timestamp"] * FPS
            if not np.isfinite(start) or start < 0 or abs(start - round(start)) > .01:
                raise ValueError(f"{dataset}: episode {eid} has an unaligned {camera} timestamp")
            path = info["video_path"].format(video_key=key, chunk_index=ep[f"{field}/chunk_index"],
                                             file_index=ep[f"{field}/file_index"])
            videos[dataset / path].append((round(start), lo, hi))
    if previous != total:
        raise ValueError(f"{dataset}: episode metadata does not cover all frames")
    windows = {split: np.concatenate(items) if items else np.empty((0, 2), dtype=np.int64)
               for split, items in windows.items()}
    chosen = np.r_[windows["train"][:, 0], windows["val"][:, 0]]
    if not len(chosen):
        raise ValueError(f"{dataset}: no eligible next-action rows in selected episodes")
    if not np.isfinite(state[chosen]).all() or not np.isfinite(actions[chosen]).all():
        raise ValueError(f"{dataset}: nonfinite state or action in a selected row")
    if delays is not None and not np.allclose(delays[chosen], 50_000_000, atol=1_000_000, rtol=0):
        raise ValueError(f"{dataset}: selected action timestamps must be about 50 ms after observations")
    for quaternion in (actions[chosen, 3:7], actions[chosen, 11:15]):
        if not np.allclose(np.linalg.norm(quaternion, axis=1), 1, atol=1e-3, rtol=0):
            raise ValueError(f"{dataset}: non-unit action quaternion")
    dst.mkdir()
    np.save(dst / "state.npy", state)
    np.save(dst / "actions.npy", actions)
    for split, items in windows.items():
        np.save(dst / f"{split}.npy", items)
    with ThreadPoolExecutor(max_workers=len(CAMERAS)) as executor:
        for job in [executor.submit(decode_camera, dst / f"{cam}.npy", total, videos)
                    for cam, videos in assignments.items()]:
            job.result()
    starts = windows["train"][:, 0]
    record = {"id": dst.name, "task": task, "instruction": instruction, "dataset": str(dataset),
              "train_episodes": sorted(train), "validation_episodes": sorted(val),
              "train_windows": len(starts), "validation_windows": len(windows["val"])}
    record.update({key: source[key] for key in ("label", "active_arms") if key in source})
    return record, state[starts], actions[starts]


def normalization(values, minimum_span, *, state):
    """Use the union of task ranges so an infrequently active arm keeps its scale."""
    values = [np.concatenate(group).astype(np.float64) for group in values if group]
    mean = np.mean([array.mean(axis=0) for array in values], axis=0)
    second = np.mean([np.square(array).mean(axis=0) for array in values], axis=0)
    low = np.min([array.min(axis=0) if state else np.quantile(array, .01, axis=0) for array in values], axis=0)
    high = np.max([array.max(axis=0) if state else np.quantile(array, .99, axis=0) for array in values], axis=0)
    midpoint = (high + low) / 2
    half_span = np.maximum(high - low, minimum_span) * .55
    return {"mean": mean.tolist(), "std": np.sqrt(np.maximum(second - mean ** 2, 0)).tolist(),
            "q01": (midpoint - half_span).tolist(), "q99": (midpoint + half_span).tolist()}


def prepare(manifest, output):
    manifest = manifest.resolve(strict=True)
    output = output.resolve()
    spec = json.loads(manifest.read_text())
    if spec.get("action_semantics") != ACTION_SEMANTICS or not spec.get("sources"):
        raise ValueError(f"manifest needs action_semantics={ACTION_SEMANTICS!r} and nonempty sources")
    paths = [(manifest.parent / entry["dataset"]).resolve() for entry in spec["sources"]]
    if len(set(paths)) != len(paths):
        raise ValueError("List each dataset once; partition its episodes within that entry.")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        records = []
        states, actions = defaultdict(list), defaultdict(list)
        for index, entry in enumerate(spec["sources"]):
            record, st, act = prepare_source(entry, temporary / f"source-{index:03d}", manifest.parent)
            records.append(record)
            if len(st):
                states[record["task"]].append(st)
                actions[record["task"]].append(act)
            print(json.dumps(record), flush=True)
        if not states or not any(record["validation_windows"] for record in records):
            raise ValueError("At least one eligible training and validation window are required.")
        stats = {"state": normalization(states.values(), STATE_MIN_SPAN, state=True),
                 "actions": normalization(actions.values(), ACTION_MIN_SPAN, state=False)}
        asset = temporary / "assets/lift"
        asset.mkdir(parents=True)
        write_json(asset / "norm_stats.json", {"norm_stats": stats})
        write_json(temporary / "dataset.json", {"schema": "rsr.pi05.arx.prepared.v1", "fps": FPS,
                   "action_semantics": ACTION_SEMANTICS, "sources": records, "tasks": deployment_tasks(records)})
        temporary.rename(output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.manifest, args.output)


if __name__ == "__main__":
    main()
