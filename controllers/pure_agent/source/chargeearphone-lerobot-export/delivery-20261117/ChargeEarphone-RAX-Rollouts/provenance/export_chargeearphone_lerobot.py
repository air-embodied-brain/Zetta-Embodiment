#!/usr/bin/env python3
"""Project saved ChargeEarphone RGB/state to LeRobot v3 without rerunning simulation."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

import numpy as np

FPS = 20
SPEED_CAP = 0.2
CAMERAS = {"front_rgb": "head", "left_rgb": "left_wrist", "right_rgb": "right_wrist"}
BASE = Path(__file__).resolve().parent
FEATURES = ("observation.state", "source.eef_pose", "action")
COHORT = {
    "h20": ("earphone-h20-30", "earphone30-v1"),
    "h100": ("earphone30_1", "earphone30_2", "earphone30_3", "earphone-v02"),
}
H20_VERIFIED = {"ce-multitask-r09-029": "029", "ce-multitask-r10-156": "156",
                "ce-multitask-r11-003": "003", "ce-multitask-r13-095": "095"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(root, host):
    rows = []
    for name in COHORT[host]:
        batch = root / "artifacts" / f"chargeearphone-collection-{name}"
        summary = batch / "summary.json"
        if summary.is_file():
            results = read(summary)["results"]
        elif name == "earphone-v02" and batch.is_dir():
            # Snapshot completed results from a live collection.
            results = [read(p) for p in sorted(batch.glob("*/result.json"))]
        else:
            continue
        for result in results:
            if result.get("success") is not True:
                continue
            attempt = f"{result['slot']:03d}-{result['attempt']:02d}"
            scene = re.search(r"[0-9]{3}$", result["source"]).group()
            attempt_path = batch / attempt
            rows.append(dict(id=f"{host}--{name}--{attempt}", host=host, scene=scene,
                             root=result["root"], controller_sha256=result.get("controller_sha256"),
                             accepted_by=(result.get("adjudication") or {}).get("source", "rollout_evaluator"),
                             result_path=str(attempt_path / "result.json")))
    if host == "h20":
        for run, scene in H20_VERIFIED.items():
            record_root = root / "runtime" / run
            score = record_root / "agent-workspace/output" / f"offline-support-{run.split('-')[2]}.json"
            if not score.is_file() or read(score)["geometry_pass"] is not True:
                continue
            rows.append(dict(id=f"{host}--{run}", host=host, scene=scene, root=str(record_root),
                             controller_sha256="1bd7de6659ebfa30a7cd7406052fae4313e8faa4b428ea52f150499b3f2677ce",
                             accepted_by="independent_validation", result_path=str(score)))
        checked = root / "artifacts/charge-earphone-verify-new-20261116/QUALIFYING_RUNS.json"
        if checked.is_file():
            for result in read(checked):
                assert result["geometry"]["geometry_pass"] and result["agent_interventions"] == 0
                run = result["run"]
                rows.append(dict(id=f"{host}--{run}", host=host, scene=result["layout"],
                                 root=str(root / "runtime" / run), controller_sha256=result["controller_sha256"],
                                 accepted_by="independent_validation", result_path=str(checked)))
    return rows


def slerp(a, b, t):
    orig = np.sum(a*b, axis=1)
    b = np.where((orig < 0)[:, None], -b, b)
    angle = np.arccos(np.clip(np.abs(orig), 0, 1))
    sin_angle = np.sin(angle)
    weight_a, weight_b = 1-t, t.copy()
    active = sin_angle > 1e-8
    weight_a[active] = np.sin((1-t[active])*angle[active]) / sin_angle[active]
    weight_b[active] = np.sin(t[active]*angle[active]) / sin_angle[active]
    out = weight_a[:, None]*a + weight_b[:, None]*b
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def project(raw, sdk, anchor, height):
    native = raw["joints"]["positions"]
    measured = {"dof_names": list(native), "joint_positions": list(native.values()),
                "simulation_time_s": raw["simulation_time_s"], "session_step": raw["steps"]}
    projection = sdk.project_state(measured, raw, height_sdk=height,
                                   height_provenance="ChargeEarphone Agent-Sim reference anchor")
    state = projection["state17"]
    eef = [projection["workers"][arm]["ee_pose"] for arm in ("left", "right")]
    measured_left = state[:7] + eef[0]
    state[:7] = anchor["joints_gripper"]
    eef[0] = anchor["eef"]
    return state, eef, raw["lift"]["height_m"], measured_left


def capture_states(root, sdk, contract):
    folder = root / "agent-workspace/runtime/frames"
    records = []
    for path in sorted(folder.glob("*/metadata.json")):
        frame = read(path)
        meta = frame["metadata"]
        stamp = float(meta["simulation_time_s"])
        if not math.isfinite(stamp):
            raise ValueError("Nonfinite simulation timestamp")
        if records and stamp < records[-1][0] - 1e-7:
            raise ValueError("Simulation time went backward inside one episode")
        if not all((path.parent / (cam + ".png")).is_file() for cam in CAMERAS):
            raise ValueError(f"Camera set incomplete in {path.parent}")
        raw = meta["robot_state"]
        np.testing.assert_allclose(raw["simulation_time_s"], stamp, rtol=0, atol=1e-7)
        point = project(raw, sdk, contract["inactive_arm_reference"], contract["height_reference"])
        item = (stamp, float(frame["wall_time"]), int(frame["sequence"]), path.parent, *point)
        if records and abs(stamp-records[-1][0]) <= 1e-7:
            records[-1] = item
        else:
            records.append(item)
    if len(records) < 4:
        raise ValueError(f"Insufficient recorded states: {len(records)}")
    return records


def retime(records):
    times, wall, ids, _, states, ee, native_lift, _ = zip(*records)
    times, wall, ids, states, ee, native_lift = map(np.asarray, (times, wall, ids, states, ee, native_lift))
    assert np.isfinite(states).all() and np.isfinite(ee).all()
    np.testing.assert_allclose(np.linalg.norm(ee[:, :, 3:], axis=-1), 1, rtol=0, atol=1e-5)
    for i in range(1, len(ee)):
        negative = np.sum(ee[i-1, :, 3:] * ee[i, :, 3:], axis=1) < 0
        ee[i, negative, 3:] *= -1
    dt = np.diff(times)
    if not np.all(dt > 0):
        raise ValueError("Expected strictly increasing source simulation clock")
    distances = np.linalg.norm(np.diff(ee[:, :, :3], axis=0), axis=-1).max(axis=1)
    nominal = np.maximum(1, np.ceil(dt*FPS-1e-4).astype(int))
    ticks = np.maximum(nominal, np.ceil(distances*FPS/SPEED_CAP-1e-8).astype(int))
    parent = np.repeat(np.arange(len(ticks)), ticks)
    t = np.concatenate([np.arange(count)/count for count in ticks])

    def interp(a):
        dims = (slice(None),) + (None,)*(a.ndim-1)
        weight = t[dims]
        return a[parent]*(1-weight) + a[parent+1]*weight

    state = np.concatenate((interp(states), states[-1:]))
    eef = np.concatenate((interp(ee), ee[-1:]))
    for arm in range(2):
        eef[:-1, arm, 3:] = slerp(ee[parent, arm, 3:], ee[parent+1, arm, 3:], t)
    eef[np.flatnonzero(t == 0)] = ee[parent[t == 0]]
    eef[:, 0] = ee[0, 0]
    np.testing.assert_allclose(state[:-1][t == 0], states[parent[t == 0]], rtol=0, atol=1e-10)
    np.testing.assert_allclose(eef[:-1][t == 0], ee[parent[t == 0]], rtol=0, atol=1e-8)
    if np.max(np.linalg.norm(np.diff(eef[:, :, :3], axis=0), axis=2))*FPS > SPEED_CAP+1e-7:
        raise ValueError("Retiming violated speed cap")
    clock = np.r_[interp(times), times[-1]]
    coordinates = np.r_[interp(ids), float(ids[-1])]
    nearest = parent + (t > 0.5)
    n = len(t)
    interpolated = t > 0
    repeated = np.r_[False, np.diff(nearest) == 0]
    cols = {
        "observation.state": state[:-1].astype(np.float32),
        "source.eef_pose": eef[:-1].reshape(n, 14).astype(np.float32),
        "action": np.column_stack((eef[1:, 0], state[1:, 6], eef[1:, 1], state[1:, 13])).astype(np.float32),
        "quality.state_valid": np.ones(n, bool),
        "quality.action_valid": np.ones(n, bool),
        "quality.valid": np.ones(n, bool),
        "quality.camera_valid": np.ones((n, 3), bool),
        "next.done": np.arange(n) == n-1,
        "source.camera_frame_index": np.tile(ids[nearest, None], (1, 3)),
        "source.camera_offset_ms": np.tile(((times[nearest]-clock[:-1])*1000)[:, None], (1, 3)).astype(np.float32),
        "source.recording_frame_coordinate": coordinates[:-1],
        "source.target_frame_coordinate": coordinates[1:],
        "source.simulation_time_s": clock[:-1],
        "source.target_simulation_time_s": clock[1:],
        "source.wall_time_s": interp(wall),
        "source.state_valid_mask": np.tile(np.r_[np.ones(16, bool), False], (n, 1)),
        "source.height_imputed": np.ones(n, bool),
        "source.action_hold_mask": np.tile([True, False], (n, 1)),
        "source.bridge_to_next": np.zeros(n, bool),
        "source.observation_interpolated": interpolated,
        "source.target_interpolated": np.r_[interpolated[1:], False],
        "source.interpolation_weight": t,
        "source.interpolation_bracket": np.column_stack((ids[parent], ids[parent+1])),
        "source.retained_rgb_frame_index": np.arange(n, dtype=np.int64),
        "source.camera_repeated": repeated,
        "source.lift_height_m": interp(native_lift),
    }
    return cols, nearest, {
        "frames": n, "recorded_distinct_states": len(records),
        "simulation_seconds": float(times[-1] - times[0]),
        "native_gap_median_s": float(np.median(dt)), "native_gap_max_s": float(np.max(dt)),
        "interpolated_frames": int(interpolated.sum()), "repeated_rgb_frames": int(repeated.sum()),
        "slowdown_added_frames": int((ticks-nominal).sum()),
    }


def encode_video(records, nearest, camera, dest):
    from imageio_ffmpeg import get_ffmpeg_exe
    from PIL import Image

    command = [get_ffmpeg_exe(), "-v", "error", "-nostdin", "-n", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-s", "320x240", "-r", str(FPS), "-i", "pipe:0", "-an",
               "-c:v", "libx264", "-threads", "1", "-crf", "18", "-preset", "veryfast",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dest)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        prev = None
        for i in nearest:
            if i != prev:
                path = records[i][3] / (camera + ".png")
                with Image.open(path) as image:
                    if image.size != (320, 240):
                        raise ValueError(f"Unexpected source dimensions: {path} {image.size}")
                    packet = image.convert("RGB").tobytes()
                prev = i
            encoder.stdin.write(packet)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError(f"FFmpeg failed for {dest}")


def pack_one(row, output, sdk, contract):
    root = Path(row["root"])
    host_state = read(root / "host.json")
    if host_state["status"] != "closed":
        raise ValueError(f"Source host is not closed: {root}")
    identity = host_state["instance_id"]
    trial = read(root / "trial-result.json")
    if trial.get("instance_id") != identity:
        raise ValueError(f"Terminal trial identity mismatch: {root}")
    records = capture_states(root, sdk, contract)
    cols, indices, audit = retime(records)
    directory = output / row["id"]
    directory.mkdir()
    np.savez_compressed(directory / "data.npz", **cols)
    # Keep aligned measurements before resampling, including the actual inactive arm and metric lift.
    np.savez_compressed(directory / "measured.npz",
                        simulation_time_s=[r[0] for r in records], wall_time_s=[r[1] for r in records],
                        sequence=[r[2] for r in records], sdk_state17=[r[4] for r in records],
                        sdk_eef14=np.array([r[5] for r in records]).reshape(-1, 14),
                        native_lift_m=[r[6] for r in records], measured_left_sdk_state_pose=[r[7] for r in records])
    for camera, dest in CAMERAS.items():
        encode_video(records, indices, camera, directory / f"{dest}.mp4")
    result_path = Path(row["result_path"])
    acceptance = read(result_path)
    if isinstance(acceptance, list):
        acceptance, = [item for item in acceptance if item["run"] == root.name]
    record = dict(row, **audit, instance_id=identity, result_sha256=sha(result_path),
                  terminal_evaluation=trial["evaluation"], acceptance_record=acceptance,
                  sdk_calibration_sha256=sdk.profile_sha256)
    record["sha256"] = {p.name: sha(p) for p in directory.iterdir()}
    save(directory / "episode.json", record)
    return record


def pack(args):
    from sdk_alignment import SDKAlignment

    output = args.output.resolve()
    output.mkdir()
    contract = read(BASE / "reference-signals.json")
    sdk = SDKAlignment(BASE / "sdk-profile.json")
    rows = inventory(args.rax.resolve(), args.host)
    save(output / "snapshot.json", {"started_at": time.time(), "sources": rows})
    with ThreadPoolExecutor(args.workers) as pool:
        records = []
        for record in pool.map(lambda row: pack_one(row, output, sdk, contract), rows):
            records.append(record)
            print(args.host, len(records), "/", len(rows), record["id"], record["frames"], flush=True)
    save(output / "packed.json", {"records": [record["id"] for record in records]})
    print(f"Packed {len(records)} {args.host} episodes", flush=True)


def arrow(values):
    import pyarrow as pa

    if values.ndim == 1:
        return pa.array(values)
    return pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), values.shape[1])


def stats(values):
    values = np.asarray(values, dtype=np.float64)
    quantiles = np.quantile(values, [.01, .10, .50, .90, .99], axis=0)
    return dict(min=values.min(0).tolist(), max=values.max(0).tolist(),
                mean=values.mean(0).tolist(), std=values.std(0).tolist(), count=[len(values)],
                **dict(zip(("q01", "q10", "q50", "q90", "q99"), quantiles.tolist())))


def normalization(values, minimum, state=False):
    values = np.asarray(values, dtype=np.float64)
    bounds = (values.min(0), values.max(0)) if state else np.quantile(values, [.01, .99], axis=0)
    low, high = bounds
    width = np.maximum(high-low, minimum)
    center = (low+high)/2
    return dict(mean=values.mean(0).tolist(), std=values.std(0).tolist(),
                q01=(center-.55*width).tolist(), q99=(center+.55*width).tolist())


def assemble(args):
    import pyarrow as pa
    import pyarrow.parquet as pq

    reference = args.reference.resolve()
    output = args.output.resolve()
    output.mkdir()
    seen = {entry["instance_id"] for entry in read(reference/"meta/conversion.json")["runs"]}
    records, duplicates = [], []
    for packed in args.packages:
        for key in read(packed/"packed.json")["records"]:
            source = packed/key
            item = read(source/"episode.json")
            if item["instance_id"] in seen:
                duplicates.append(item["id"])
                continue
            seen.add(item["instance_id"])
            records.append((item, source))
    counts = Counter(record["scene"] for record, _ in records)
    holdout = args.validation_layout or min(counts, key=lambda key: (abs(counts[key]-.10*len(records)), key))
    if holdout not in counts:
        raise ValueError(f'No episodes from validation layout {holdout}')
    assert len(counts) > 1
    ordered = sorted(records, key=lambda pair: (pair[0]["scene"] == holdout, pair[0]["id"]))
    train_count = len(records)-counts[holdout]
    offset = 0
    episodes, metadata, collected, train = [], [], [], []
    sources = sorted({r["id"].rsplit("--", 1)[0] for r, _ in records})
    instruction = "Place the earphone case on the wireless charging stand."
    data_dir = output/"data/chunk-000"
    data_dir.mkdir(parents=True)
    numeric = output/"provenance/numeric-support"
    numeric.mkdir(parents=True)

    for ei, (record, source) in enumerate(ordered):
        for name, digest in record["sha256"].items():
            if sha(source/name) != digest:
                raise ValueError(f"Packed file hash changed: {source/name}")
        with np.load(source/"data.npz", allow_pickle=False) as arrays:
            columns = {key: arrays[key] for key in arrays.files}
        n = record["frames"]
        columns.update({
            "source.episode_index": np.full(n, int(record["scene"]), np.int64),
            "source.collection_index": np.full(n, sources.index(record["id"].rsplit("--", 1)[0]), np.int64),
            "timestamp": (np.arange(n)/FPS).astype(np.float32),
            "frame_index": np.arange(n, dtype=np.int64),
            "episode_index": np.full(n, ei, np.int64),
            "index": np.arange(offset, offset+n, dtype=np.int64),
            "task_index": np.zeros(n, np.int64),
        })
        next_pose = columns["source.eef_pose"][1:].reshape(-1, 2, 7)
        next_state = columns["observation.state"][1:]
        np.testing.assert_array_equal(columns["action"][:-1], np.column_stack(
            (next_pose[:, 0], next_state[:, 6], next_pose[:, 1], next_state[:, 13])))
        with np.load(source/"measured.npz", allow_pickle=False) as m:
            eef_final = m["sdk_eef14"][-1].reshape(2, 7).astype(np.float32)
            gripper_final = m["sdk_state17"][-1, [6, 13]].astype(np.float32)
        actual = columns["action"][-1].reshape(2, 8)
        np.testing.assert_allclose(actual[:, :3], eef_final[:, :3], atol=1e-6)
        np.testing.assert_allclose(np.abs((actual[:, 3:7]*eef_final[:, 3:]).sum(axis=1)), 1, atol=1e-6)
        np.testing.assert_array_equal(actual[:, 7], gripper_final)
        assert columns["next.done"][-1] and columns["next.done"].sum()==1

        pq.write_table(pa.table({key: arrow(value) for key, value in columns.items()}),
                       data_dir/f"file-{ei:03d}.parquet", compression="zstd")
        meta = {"episode_index": ei, "tasks": [instruction], "length": n,
                "data/chunk_index": 0, "data/file_index": ei,
                "dataset_from_index": offset, "dataset_to_index": offset+n,
                "meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0}
        for camera in CAMERAS.values():
            key = f"observation.images.{camera}"
            video_dir = output/f"videos/{key}/chunk-000"
            video_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source/f"{camera}.mp4", video_dir/f"file-{ei:03d}.mp4")
            for k, v in dict(chunk_index=0, file_index=ei, from_timestamp=0., to_timestamp=n/FPS).items():
                meta[f"videos/{key}/{k}"] = v
        for feature in FEATURES:
            for key, value in stats(columns[feature]).items():
                meta[f"stats/{feature}/{key}"] = value
        metadata.append(meta)
        dense = {feature: columns[feature] for feature in FEATURES}
        collected.append(dense)
        split = "train" if ei < train_count else "val"
        if split == "train":
            train.append(dense)
        shutil.copyfile(source/"measured.npz", numeric/f"{record['id']}.npz")
        episodes.append(dict(record, episode_index=ei, split=split, split_group=f"scene-{record['scene']}",
                             dataset_from_index=offset, dataset_to_index=offset+n,
                             measured_support=str((numeric/f"{record['id']}.npz").relative_to(output))))
        offset += n

    info = read(reference/"meta/info.json")
    prototype = info["features"]
    info["features"] = {key: prototype.get(key, dict(dtype=str(value.dtype), shape=list(value.shape[1:]) or [1],
                                                     names=None))
                        for key, value in columns.items()}
    info["features"].update({key: value for key, value in prototype.items()
                             if key.startswith("observation.images.")})
    info.update(total_episodes=len(episodes), total_frames=offset, total_tasks=1, fps=FPS,
                splits={"train": f"0:{train_count}", "val": f"{train_count}:{len(episodes)}"})
    save(output/"meta/info.json", info)
    meta_path = output/"meta/episodes/chunk-000/file-000.parquet"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(metadata), meta_path)
    shutil.copyfile(reference/"meta/tasks.parquet", output/"meta/tasks.parquet")
    save(output/"meta/stats.json", {key: stats(np.concatenate([item[key] for item in collected]))
                                   for key in FEATURES})
    train_state = np.concatenate([item["observation.state"] for item in train])
    train_action = np.concatenate([item["action"] for item in train])
    norm = {"state": normalization(train_state, np.array([.02]*6+[.1]+[.02]*6+[.1,.02,.02,.1]), True),
            "actions": normalization(train_action, np.tile([.01]*3+[.02]*4+[.1], 2))}
    save(output/"assets/lift/norm_stats.json", {"norm_stats": norm})
    save(output/"split_episodes.json", {"train": list(range(train_count)),
                                       "val": list(range(train_count, len(records)))})
    save(output/"episode_ranges.json", {"episodes": episodes})
    save(output/"provenance/source_inventory.json", {"scene_counts": counts, "duplicates_skipped": duplicates,
                                                     "source_collections": sources, "episodes": episodes})
    contract = read(BASE/"reference-signals.json")
    conversion = {
        "schema": "rax.chargeearphone.rollouts.lerobot.v1", "reference": str(reference), "instruction": instruction,
        "fps": FPS, "source_episodes": len(episodes), "frames": offset, "validation_scene": holdout,
        "action_semantics": "Next retained state-derived virtual SDK EEF (XYZ, wxyz) and gripper, including the measured terminal target",
        "timing": "Measured simulation clock, all distinct states preserved; slow-only subdivision at up to 20 Hz virtual playback, continuous values linear and quaternion SLERP",
        "interpolated_frames": sum(e["interpolated_frames"] for e in episodes),
        "repeated_rgb_frames": sum(e["repeated_rgb_frames"] for e in episodes),
        "rgb": "Nearest original synchronous RGB triplet, H.264 CRF18 at 20 fps; original frame IDs and offsets retained",
        "idle_frames_removed": 0, "source_raw_modified": False,
        "translation_cap_m_s": SPEED_CAP, "height_imputed": True,
        "height_reference": contract["height_reference"], "inactive_arm_reference": contract["inactive_arm_reference"],
        "sdk_calibration_sha256": sha(BASE/"sdk-profile.json"),
        "state_order": prototype["observation.state"]["names"], "action_order": prototype["action"]["names"],
    }
    save(output/"meta/conversion.json", conversion)
    save(output/"SIGNAL_SCHEMA.json", conversion)
    shutil.copyfile(BASE/"sdk-profile.json", output/"provenance/sdk-profile.json")
    shutil.copyfile(Path(__file__), output/"provenance/export_chargeearphone_lerobot.py")
    (output/"README.md").write_text(
        f"# ChargeEarphone RAX Rollouts\n\nLeRobot v3 with {len(records)} accepted episodes and {offset} rows at 20 Hz. "
        f"Scene {holdout} is held out for validation ({train_count} train, {counts[holdout]} validation).\n\n"
        "Three synchronized RGB streams, virtual SDK state17 and next-state action16 follow the reference dataset. "
        "Source captures are sparse. 20 Hz playback uses marked numeric interpolation and nearest recorded RGB, "
        "including repeated frames. The final action targets the last measured state in each episode. "
        "The SDK lift and inactive left arm use the reference anchors; measured metric lift and actual left-arm values "
        "are preserved in numeric provenance. The source recordings are kept in place.\n\n"
        "Success inclusion follows the controller evaluation or prior manual/independent adjudication. "
        "No additional success adjudication or idle cutting was performed.\n",
        encoding="utf-8")
    print(f"Assembled {len(records)} episodes, {offset} rows, {train_count} train, {counts[holdout]} validation", flush=True)


def validate(args):
    import av
    import pyarrow.parquet as pq
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    torch.set_num_threads(1)
    root = args.output.resolve()
    start = time.monotonic()
    info = read(root/"meta/info.json")
    entries = read(root/"episode_ranges.json")["episodes"]
    dataset = LeRobotDataset("rax/ChargeEarphone-Rollouts", root=root, video_backend="pyav",
                              delta_timestamps={"action": [i/FPS for i in range(50)]})
    assert len(dataset) == info["total_frames"] and dataset.num_episodes == len(entries) == info["total_episodes"]
    checked = 0
    for row in entries:
        i = row["episode_index"]
        n = row["frames"]
        offset = row["dataset_from_index"]
        table = pq.read_table(root/f"data/chunk-000/file-{i:03d}.parquet")
        state = np.array(table["observation.state"].to_pylist(), np.float32)
        action = np.array(table["action"].to_pylist(), np.float32)
        probes = sorted({0, n//2, n-1})
        rgb = {}
        for camera in CAMERAS.values():
            key = f"observation.images.{camera}"
            path = root/dataset.meta.get_video_file_path(i, key)
            rgb[key] = {}
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                stream.codec_context.thread_count = 1
                assert stream.frames == n and float(stream.average_rate) == FPS
                for j in probes:
                    container.seek(int(j/FPS/stream.time_base), stream=stream, backward=True)
                    for frame in container.decode(video=0):
                        if round(float(frame.pts*stream.time_base)*FPS) == j:
                            rgb[key][j] = frame.to_ndarray(format="rgb24")
                            break
                    assert j in rgb[key], (path, j)
        for j in probes:
            example = dataset[offset+j]
            np.testing.assert_array_equal(example["observation.state"].numpy(), state[j])
            actual = np.minimum(j+np.arange(50), n-1)
            np.testing.assert_array_equal(example["action"].numpy(), action[actual])
            np.testing.assert_array_equal(example["action_is_pad"].numpy(), j+np.arange(50) >= n)
            assert int(example["episode_index"]) == i
            for key in rgb:
                decoded = np.rint(example[key].numpy().transpose(1, 2, 0)*255).astype(np.uint8)
                np.testing.assert_array_equal(decoded, rgb[key][j])
            checked += 1
        if (i+1)%20 == 0:
            print(f"Reader checked {i+1}/{len(entries)} episodes", flush=True)
    report = dict(status="passed", reader=f"unmodified LeRobot {version('lerobot')}, PyAV",
                  episodes=len(entries), frames=len(dataset), sample_packets=checked,
                  exact_encoded_rgb_comparisons=checked*3, action_horizon=50,
                  episode_padding_checked=True, elapsed_s=round(time.monotonic()-start, 2))
    save(root/"official_reader_validation.json", report)
    manifest = {str(path.relative_to(root)): {"sha256": sha(path), "bytes": path.stat().st_size}
                for path in sorted(root.rglob("*")) if path.is_file()
                and path.name not in ("FILE_MANIFEST.json", "READY.json")}
    save(root/"FILE_MANIFEST.json", manifest)
    save(root/"READY.json", dict(status="validated", format="LeRobot-v3", episodes=len(entries), frames=len(dataset),
                                 manifest_sha256=sha(root/"FILE_MANIFEST.json"),
                                 payload_bytes=sum(item["bytes"] for item in manifest.values())))
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    a = commands.add_parser("pack")
    a.add_argument("--host", choices=tuple(COHORT), required=True)
    a.add_argument("--rax", type=Path, required=True)
    a.add_argument("--workers", type=int, default=8)
    a.set_defaults(function=pack)
    a = commands.add_parser("assemble")
    a.add_argument("--reference", type=Path, required=True)
    a.add_argument("--packages", type=Path, nargs="+", required=True)
    a.add_argument("--validation-layout")
    a.set_defaults(function=assemble)
    a = commands.add_parser("validate")
    a.set_defaults(function=validate)
    for command in commands.choices.values():
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()

