#!/usr/bin/env python3
"""Replace an extracted RGB-D transfer episode's camera streams with Isaac replay media."""
import argparse
from contextlib import ExitStack
from fractions import Fraction
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import struct
import tarfile
import tempfile

import av
import cv2 as cv
import numpy as np

VIEWS = {"head": "front", "left_wrist": "left", "right_wrist": "right"}
DEPTH_SCALE_M = 0.0001


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_rows(path, rows):
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")


def relative_file(root, value):
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Invalid relative media path: {value}")
    return root / path


def match_rows(rows, replay_rows, origin_ns, physics_dt, partial):
    by_index = {frame["source_frame"]: frame for frame in replay_rows}
    if len(by_index) != len(replay_rows) or len({row["index"] for row in rows}) != len(rows):
        raise ValueError("Duplicate frame indices")
    if not set(by_index).issubset({row["index"] for row in rows}):
        raise ValueError("Replay references an unknown source camera frame")
    matched = []
    omitted = 0
    last_row = None
    last_frame = None
    for row in rows:
        frame = by_index.get(row["index"])
        duplicate = False
        if frame is None and last_row is not None and row.get("sample_valid") is False:
            # The final invalid wrist rows of episode 250 repeat a prior exposure.
            identity = ("host_monotonic_ns", "color_device_ms", "source_frame_index")
            if all(key in row and row[key] == last_row.get(key) for key in identity):
                frame = last_frame
                duplicate = frame is not None
        if frame is None:
            if not partial:
                raise ValueError(f"Missing replay camera frame {row['index']}")
            omitted += 1
        else:
            if omitted:
                raise ValueError("Partial replay may omit only a camera's trailing frames")
            requested_ns = round(frame["time_s"] * 1e9)
            if abs(requested_ns - (row["host_monotonic_ns"] - origin_ns)) > 1:
                raise ValueError(f"Camera host timestamp mismatch at frame {row['index']}")
            if frame.get("device_ms") is not None and abs(
                frame["device_ms"] - row["color_device_ms"]
            ) > 0.001:
                raise ValueError(f"Camera device timestamp mismatch at frame {row['index']}")
            error = frame["sim_time_s"] - frame["time_s"]
            if not math.isfinite(error) or (not frame.get("endpoint_hold") and not
                                            -1e-8 <= error <= physics_dt + 1e-8):
                raise ValueError(f"Unexpected replay timing error at frame {row['index']}: {error}")
            matched.append((row, frame, duplicate))
        last_row, last_frame = row, frame
    if not matched:
        raise ValueError("Replay has no matching frames")
    return matched, omitted


def depth_png(replay, frame, width, height, invalid_png, require_depth):
    path = frame.get("depth_file")
    if not path:
        if require_depth:
            raise ValueError(f"Missing simulated depth for frame {frame['file']}")
        return invalid_png, False
    payload = relative_file(replay, path).read_bytes()
    depth = cv.imdecode(np.frombuffer(payload, np.uint8), cv.IMREAD_UNCHANGED)
    if depth is None or depth.dtype != np.uint16 or depth.shape != (height, width):
        raise ValueError(f"Invalid uint16 depth PNG: {path}")
    return payload, True


def append_depth(archive, member_name, payload):
    member = tarfile.TarInfo(member_name)
    member.size = len(payload)
    offset = archive.offset + tarfile.BLOCKSIZE
    archive.addfile(member, io.BytesIO(payload))
    return offset


def video_summary(path, root, frames, fps):
    with av.open(str(path)) as media:
        count = sum(1 for _ in media.decode(video=0))
    if count != frames:
        raise ValueError(f"Output video decoded {count} frames instead of {frames}: {path}")
    return {"path": str(path.relative_to(root)), "frames": frames, "fps": float(fps),
            "bytes": path.stat().st_size, "sha256": sha256(path)}


def convert_camera(source, replay, target, camera, view, frame_map, physics,
                   origin_ns, partial, require_depth):
    camera_dir = Path("cameras") / camera
    output_dir = target / camera_dir
    output_dir.mkdir(parents=True)
    rows = read_rows(source / camera_dir / "frames.jsonl")
    video_rates = {r["path"]: Fraction(str(r["fps"]))
                   for r in read_rows(source / camera_dir / "videos.jsonl")}
    per_view = sorted((row for row in frame_map if row["view"] == view), key=lambda row: row["index"])
    if [row["index"] for row in per_view] != list(range(len(per_view))):
        raise ValueError(f"{view}: replay video frame indices are not contiguous")
    matches, omitted = match_rows(rows, per_view, origin_ns, physics["physics_dt_s"], partial)
    video_path = replay / "sim_rgb" / f"{view}.mp4"
    if sha256(video_path) != physics["video_sha256"][view]:
        raise ValueError(f"{view}: replay video differs from the physics report")
    output_rows, videos = [], []
    depth_count = 0
    with av.open(str(video_path)) as video, ExitStack() as archives:
        decoded = video.decode(video=0)
        stream = video.streams.video[0]
        width, height = stream.codec_context.width, stream.codec_context.height
        success, buffer = cv.imencode(".png", np.zeros((height, width), dtype=np.uint16))
        if not success:
            raise RuntimeError("Could not encode invalid depth placeholder")
        invalid_png = buffer.tobytes()
        depth_archives = {}
        active_video = None
        active_path = None
        frame_number = 0
        sim_index = -1
        image = None
        try:
            for original, match, duplicate in matches:
                requested_index = match["index"]
                if requested_index < sim_index:
                    raise ValueError(f"{view}: replay frame indices moved backwards")
                while sim_index < requested_index:
                    frame = next(decoded, None)
                    if frame is None:
                        raise ValueError(f"{view}: video ended before replay frame {requested_index}")
                    image = frame.to_ndarray(format="yuv420p")
                    sim_index += 1
                video_name = original["rgb_video"]
                if video_name != active_path:
                    if active_video is not None:
                        finish_video(active_video, encoder)
                        active_video = None
                        videos.append(video_summary(video_out, target, frame_number, fps))
                    fps = video_rates[video_name]
                    video_out = relative_file(target, video_name)
                    active_video = av.open(str(video_out), mode="w", options={"movflags": "+faststart"})
                    encoder = active_video.add_stream("libx264", rate=fps,
                                                      options={"crf": "18", "preset": "veryfast"})
                    encoder.width, encoder.height, encoder.pix_fmt = width, height, "yuv420p"
                    encoder.codec_context.thread_count = 2
                    frame_number, active_path = 0, video_name
                to_encode = av.VideoFrame.from_ndarray(image, format="yuv420p")
                to_encode.pts = frame_number
                to_encode.time_base = 1 / fps
                for packet in encoder.encode(to_encode):
                    active_video.mux(packet)
                depth_name = original["depth_archive"]
                if depth_name not in depth_archives:
                    depth_archives[depth_name] = archives.enter_context(
                        tarfile.open(relative_file(target, depth_name), "w", format=tarfile.USTAR_FORMAT)
                    )
                payload, depth_rendered = depth_png(replay, match, width, height, invalid_png, require_depth)
                offset = append_depth(depth_archives[depth_name], original["depth_member"], payload)
                row = dict(original)
                row.update(rgb_video_frame=frame_number, rgb_video_pts=frame_number,
                           rgb_video_time_base=[fps.denominator, fps.numerator], rgb_lossy=True,
                           png_compression="simulated_png", depth_offset=offset,
                           depth_length=len(payload), depth_sha256=hashlib.sha256(payload).hexdigest(),
                           simulation={"replay_frame": requested_index,
                                       "replay_source_frame": match["source_frame"],
                                       "sim_time_s": match["sim_time_s"],
                                       "timing_error_s": match["timing_error_s"],
                                       "endpoint_hold": match["endpoint_hold"],
                                       "reused_source_exposure": duplicate,
                                       "depth_rendered": depth_rendered})
                # The simulated color and depth share the RGB acquisition timestamp.
                for field in ("device_ms", "frame_number", "timestamp_domain"):
                    row["depth_" + field] = row["color_" + field]
                output_rows.append(row)
                frame_number += 1
                depth_count += int(depth_rendered)
            if sim_index + 1 != len(per_view) or next(decoded, None) is not None:
                raise ValueError(f"{view}: decoded video and replay map lengths differ")
            finish_video(active_video, encoder)
            active_video = None
            videos.append(video_summary(video_out, target, frame_number, fps))
        finally:
            if active_video is not None:
                active_video.close()
    if depth_count not in (0, len(output_rows)):
        raise ValueError(f"{view}: inconsistent simulated depth coverage")
    write_rows(output_dir / "frames.jsonl", output_rows)
    write_rows(output_dir / "videos.jsonl", videos)
    verify_depth(target, output_rows)
    return {"output_frames": len(output_rows), "omitted_trailing_frames": omitted,
            "reused_source_exposures": sum(dup for _, _, dup in matches),
            "endpoint_holds": sum(bool(match["endpoint_hold"]) for _, match, _ in matches),
            "max_abs_sim_time_error_ms": max(
                abs(match["sim_time_s"] - match["time_s"]) * 1000 for _, match, _ in matches
            ),
            "depth_frames_rendered": depth_count,
            "depth_placeholder_frames": len(output_rows) - depth_count,
            "image_bytes": sum(video["bytes"] for video in videos) +
                           sum(row["depth_length"] for row in output_rows)}


def finish_video(container, stream):
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def verify_depth(target, rows):
    with ExitStack() as stack:
        streams = {}
        for row in rows:
            name = row["depth_archive"]
            if name not in streams:
                streams[name] = stack.enter_context(relative_file(target, name).open("rb"))
            stream = streams[name]
            stream.seek(row["depth_offset"])
            data = stream.read(row["depth_length"])
            if hashlib.sha256(data).hexdigest() != row["depth_sha256"]:
                raise ValueError(f"Depth archive offset failed verification: {name}:{row['depth_member']}")


def update_calibration(manifest, calibration):
    for camera, view in VIEWS.items():
        record = manifest["calibration"][camera]
        sim = calibration["cameras"][view]
        intrinsic = sim["intrinsics"]
        geometry = sim.get("recorded_rgb_geometry")
        matrix = np.asarray(intrinsic["K"], dtype=float)
        width, height = intrinsic["width"], intrinsic["height"]
        if geometry:
            width, height = geometry["recorded_size"]
            if intrinsic["distortion_model"] != "opencv_forward_brown":
                intrinsic = calibration["shared_reference_rgb_intrinsics"]
                matrix = np.asarray(geometry["recorded_pixel_from_reference_pixel"]) @ np.asarray(intrinsic["K"])
        record.update(serial=f"isaacsim-{view}", depth_aligned_to_color=True,
                      depth_scale_m=DEPTH_SCALE_M,
                      depth_to_color={"rotation_column_major": np.eye(3).ravel().tolist(),
                                      "translation_m": [0.0, 0.0, 0.0]})
        # The full affine/distortion calibration stays in the replay sidecar.
        record["color_intrinsics"] = {
            "width": width, "height": height, "fx": matrix[0, 0], "fy": matrix[1, 1],
            "ppx": matrix[0, 2], "ppy": matrix[1, 2],
            "distortion_model": intrinsic["distortion_model"],
            "coeffs": intrinsic["distortion_coefficients"],
        }
        record["depth_intrinsics"] = dict(record["color_intrinsics"])
        record["camera_to_robot_extrinsics"] = None
        record["replay_calibration"] = {"path": "_source/replay_calibration.json", "view": view}


def clip_robot_streams(source, target, manifest, origin_ns, cutoff_ns):
    def keep(timestamp):
        return origin_ns <= timestamp <= cutoff_ns

    def copy_json_prefix(name):
        rows = []
        with (source / name).open("rb") as src, (target / name).open("wb") as dst:
            for line in src:
                if line.strip():
                    row = json.loads(line)
                    if keep(row["host_monotonic_ns"]):
                        dst.write(line)
                        rows.append(row)
        return rows

    states = copy_json_prefix("states.jsonl")
    events = copy_json_prefix("events.jsonl")
    if not states:
        raise ValueError("Clip contains no states")
    counts = manifest["counts"]
    counts["states"] = len(states)
    counts["events"] = len(events)
    counts["commands"] = sum(event["type"] == "command_dispatched" for event in events)
    manifest["feedback_coverage"] = sum(bool(row["feedback_complete"]) for row in states) / len(states)
    record = struct.Struct("<QQ16s")
    for bus in counts.get("can", {}):
        path = Path("can") / f"{bus}.bin"
        payload = (source / path).read_bytes()
        selected = bytearray()
        for offset, (timestamp, _, _) in enumerate(record.iter_unpack(payload)):
            if keep(timestamp):
                start = offset * record.size
                selected.extend(payload[start:start + record.size])
        (target / path).write_bytes(selected)
        counts["can"][bus] = len(selected) // record.size

    manifest["recording_start_monotonic_ns"] = origin_ns
    manifest["recording_end_monotonic_ns"] = cutoff_ns
    manifest["duration_s"] = (cutoff_ns - origin_ns) / 1e9


def convert(source, replay, output, partial=False, require_depth=False, clip_seconds=None):
    source, replay, output = (path.resolve() for path in (source, replay, output))
    if output.exists() or output.is_relative_to(source) or output.is_relative_to(replay):
        raise ValueError("Output must be a new directory outside both inputs")
    physics = read_json(replay / "physics.json")
    frame_map = read_json(replay / "frame_map.json")
    if any("depth_file" in frame for frame in frame_map):
        depth = physics.get("depth", {})
        if depth.get("units_m") != DEPTH_SCALE_M or depth.get("invalid_value") != 0:
            raise ValueError("Replay depth metadata must declare 0.0001 m/unit and zero invalid")
    expected_map = physics.get("output_sha256", {}).get("frame_map.json")
    if expected_map and sha256(replay / "frame_map.json") != expected_map:
        raise ValueError("Replay frame map differs from the physics report")
    state_hash = sha256(source / "states.jsonl")
    if state_hash != physics["input_sha256"]["states"]:
        raise ValueError("Replay was generated from a different state stream")
    with (source / "states.jsonl").open() as stream:
        origin_ns = json.loads(next(stream))["host_monotonic_ns"]
    manifest = read_json(source / "manifest.json")
    if manifest["schema"]["version"] != "chenfu-rgbd20-transfer-v1":
        raise ValueError("Expected an extracted chenfu-rgbd20-transfer-v1 episode")
    cutoff_ns = None
    if clip_seconds is not None:
        if not math.isfinite(clip_seconds) or clip_seconds <= 0:
            raise ValueError("Clip duration must be finite and positive")
        step = physics["physics_dt_s"]
        if not clip_seconds - 1e-8 <= physics["physics_steps"] * step <= clip_seconds + step + 1e-8:
            raise ValueError("Clip duration must match the replay's physics interval")
        cutoff_ns = origin_ns + round(clip_seconds * 1e9)
        if any(not 0 <= round(frame["time_s"] * 1e9) <= cutoff_ns - origin_ns
               for frame in frame_map):
            raise ValueError("Replay contains camera timestamps outside the clip")
        partial = True
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".episode-conversion-") as temp:
        target = Path(temp) / output.name
        target.mkdir()
        for path in source.iterdir():
            if path.name in {"cameras", "manifest.json", "resampling.json", "_TRANSFER_SHA256.json"}:
                continue
            dest = target / path.name
            if path.is_dir():
                ignore = None
                if cutoff_ns is not None:
                    ignore = shutil.ignore_patterns("._*", "cameras") if path.name == "_source" else shutil.ignore_patterns("._*")
                shutil.copytree(path, dest, ignore=ignore)
            else:
                shutil.copy2(path, dest)
        copied = ["states.jsonl", "events.jsonl"]
        if (source / "can").is_dir():
            copied.extend(str(path.relative_to(source)) for path in sorted((source / "can").rglob("*"))
                          if path.is_file() and (cutoff_ns is None or not path.name.startswith("._")))
        if any(sha256(source / name) != sha256(target / name) for name in copied):
            raise ValueError("Copied robot state, action, or CAN bytes differ")
        cameras = {
            camera: convert_camera(source, replay, target, camera, view, frame_map, physics,
                                   origin_ns, partial, require_depth)
            for camera, view in VIEWS.items()
        }
        if cutoff_ns is not None:
            for camera in cameras:
                source_frames = read_rows(source / "cameras" / camera / "frames.jsonl")
                expected = sum(origin_ns <= row["host_monotonic_ns"] <= cutoff_ns for row in source_frames)
                if cameras[camera]["output_frames"] != expected:
                    raise ValueError(f"Replay does not cover all {camera} frames in the clip")
            clip_robot_streams(source, target, manifest, origin_ns, cutoff_ns)
        source_metadata = target / "_source"
        source_metadata.mkdir(exist_ok=True)
        shutil.copy2(source / "manifest.json", source_metadata / "transfer_manifest.json")
        shutil.copy2(source / "resampling.json", source_metadata / "transfer_resampling.json")
        calibration = read_json(replay / "calibration.json")
        shutil.copy2(replay / "calibration.json", source_metadata / "replay_calibration.json")
        update_calibration(manifest, calibration)
        manifest["counts"]["rgbd"] = {camera: c["output_frames"] for camera, c in cameras.items()}
        manifest["counts"]["image_bytes"] = sum(c["image_bytes"] for c in cameras.values())
        manifest["schema"]["description"] = "Simulated camera streams and original robot streams. See resampling.json."
        manifest["visuals"] = "isaacsim_replay"
        manifest["camera_coverage"] = (
            "partial" if any(c["omitted_trailing_frames"] for c in cameras.values()) else "full"
        )
        if cutoff_ns is not None:
            manifest["camera_coverage"] = "full"
            manifest["source_recording_clip"] = {"start_monotonic_ns": origin_ns,
                                                  "end_monotonic_ns": cutoff_ns,
                                                  "duration_s": clip_seconds}
        write_json(target / "manifest.json", manifest)
        source_resampling = read_json(source / "resampling.json")
        provenance = {
            "status": "validated",
            "fps": source_resampling["fps"],
            "grid_origin": source_resampling["grid_origin"],
            "grid_end": source_resampling["grid_end"],
            "numerical_streams": "original states, events, and CAN copied byte-for-byte",
            "preserved_nonmedia_files": copied,
            "source_ref": manifest["source_ref"],
            "source_manifest_sha256": sha256(source / "manifest.json"),
            "replay_frame_map_sha256": sha256(replay / "frame_map.json"),
            "source_episode": str(source),
            "replay_directory": str(replay),
            "robot_state_action_can_preserved": copied,
            "clock": "original archive timestamps and replay source_frame match; MP4 PTS are storage ordinals",
            "rgb": "sim_rgb re-encoded to the source segment frame rate",
            "depth": "RGB-aligned simulated image-plane Z16, 0.0001 m per unit, zero invalid; RGB-only replays use all-zero PNGs",
            "depth_timestamps": "simulated depth is co-timed with simulated RGB; original color acquisition times retained",
            "coverage": manifest["camera_coverage"],
            "cameras": cameras,
        }
        if cutoff_ns is not None:
            provenance["source_recording_clip"] = manifest["source_recording_clip"]
            provenance["numerical_streams"] = "original state, action, and CAN records within the replay interval, preserved byte-for-byte"
            provenance["grid_origin"] = "replay origin (first state host_monotonic_ns)"
            provenance["grid_end"] = "inclusive replay cutoff"
            provenance["clipped_nonmedia_files"] = provenance.pop("robot_state_action_can_preserved")
            provenance.pop("preserved_nonmedia_files")
        write_json(target / "resampling.json", provenance)
        inventory = [{"path": str(path.relative_to(target)), "bytes": path.stat().st_size,
                      "sha256": sha256(path)} for path in sorted(target.rglob("*")) if path.is_file()]
        write_json(target / "_TRANSFER_SHA256.json", {"source_ref": manifest["source_ref"], "files": inventory})
        target.rename(output)
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", required=True, type=Path, help="Extracted original archive episode")
    parser.add_argument("--replay", required=True, type=Path, help="Isaac replay directory with sim_rgb and frame_map.json")
    parser.add_argument("--output", required=True, type=Path, help="New extracted archive-format episode directory")
    parser.add_argument("--require-depth", action="store_true", help="Reject RGB-only replays instead of marking depth invalid")
    parser.add_argument("--allow-partial", action="store_true",
                        help="Keep all robot data and allow an explicitly truncated camera prefix")
    parser.add_argument("--clip-seconds", type=float,
                        help="Keep only camera and robot records in the replay interval")
    args = parser.parse_args()
    report = convert(args.episode, args.replay, args.output, args.allow_partial,
                     args.require_depth, args.clip_seconds)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
