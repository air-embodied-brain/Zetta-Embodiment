"""Render or interactively inspect an exported MuJoCo visual replay model."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw" if "--viewer" in sys.argv or sys.platform != "linux" else "egl")

import cv2
import imageio_ffmpeg
import mujoco
import numpy as np


def load(directory):
    report = json.loads((directory / "export_report.json").read_text())
    model = mujoco.MjModel.from_xml_path(str(directory / "model.xml"))
    data = mujoco.MjData(model)
    replay = np.load(directory / "replay.npz", allow_pickle=False)
    body_ids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in replay["body_names"]])
    if (body_ids < 0).any():
        raise ValueError("Replay references missing model bodies")
    mocap_ids = model.body_mocapid[body_ids]
    if (mocap_ids < 0).any() or len(set(mocap_ids)) != len(mocap_ids):
        raise ValueError("Invalid or duplicate mocap body mapping")
    return report, model, data, replay, body_ids, mocap_ids


def apply_frame(model, data, replay, mocap_ids, index):
    data.mocap_pos[mocap_ids] = replay["poses"][index, :, :3]
    data.mocap_quat[mocap_ids] = replay["poses"][index, :, 3:]
    data.time = replay["timestamps"][index]
    mujoco.mj_forward(model, data)


def camera_projection(renderer, model, report):
    result = {}
    for camera in report["cameras"]:
        renderer.update_scene(mujoco.MjData(model), camera=camera["name"])
        gl = renderer.scene.camera[0]
        near = gl.frustum_near
        top, bottom = gl.frustum_top, gl.frustum_bottom
        half_width = gl.frustum_width if gl.frustum_width else (top - bottom) * report["width"] / report["height"] / 2
        projection = np.array([[near / half_width, 0, gl.frustum_center / half_width, 0],
                               [0, 2 * near / (top - bottom), (top + bottom) / (top - bottom), 0]])
        reference = np.array(camera["projection"])[:2]
        result[camera["name"]] = {"max_projection_error": float(np.max(np.abs(reference - projection))),
            "expected": reference.tolist(), "actual": projection.tolist(),
            "frustum": {key: float(getattr(gl, key)) for key in ("frustum_near", "frustum_top", "frustum_bottom", "frustum_center", "frustum_width")}}
    return result


def writer(path, width, height, fps):
    stream = imageio_ffmpeg.write_frames(str(path), (width, height), fps=fps, codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
        macro_block_size=1, ffmpeg_log_level="error", output_params=["-crf", "18", "-preset", "fast", "-movflags", "+faststart"])
    stream.send(None)
    return stream


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-dir", required=True)
    parser.add_argument("--source-artifacts")
    parser.add_argument("--source-status", choices=["unknown", "succeeded", "failed", "blocked"], default="unknown")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args()
    directory = Path(args.task_dir)
    report, model, data, replay, body_ids, mocap_ids = load(directory)
    if args.viewer:
        from mujoco import viewer as mujoco_viewer
        with mujoco_viewer.launch_passive(model, data) as viewer:
            start = time.monotonic()
            while viewer.is_running():
                index = int((time.monotonic() - start) * report["fps"]) % report["frames"]
                apply_frame(model, data, replay, mocap_ids, index)
                viewer.sync()
                time.sleep(1 / report["fps"])
        return
    width, height, fps = report["width"], report["height"], report["fps"]
    (directory / "evidence").mkdir(exist_ok=True)
    (directory / "videos").mkdir(exist_ok=True)
    sample_indices = sorted({0, report["frames"] // 4, report["frames"] // 2, 3 * report["frames"] // 4, report["frames"] - 1})
    per_view_geoms = {}
    for view in ("front", "left", "right"):
        per_view_geoms[view] = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, part["geom"])
                              for obj in report["objects"] if view not in obj["visible_views"] for part in obj["parts"]}
    max_pose_error = 0.0
    metrics = {view: {"pixel_mae_sum": 0.0, "frame_count": 0, "motion_mean_absolute_changes": [], "std_min": 999.0} for view in ("front", "left", "right")}
    captures, streams = {}, {}
    grid_stream = None
    previous = {}
    grid_width, grid_height = width * 3, height * 3 + 4 * 28
    if args.source_artifacts:
        source = Path(args.source_artifacts)
        source_status = args.source_status
        for kind in ("real_rgb", "sim_rgb"):
            for view in metrics:
                capture = cv2.VideoCapture(str(source / kind / (view + ".mp4")))
                if not capture.isOpened():
                    raise ValueError(f"Cannot decode source: {kind}/{view}.mp4")
                if int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != report["frames"]:
                    raise ValueError(f"Source frame count mismatch: {kind}/{view}")
                if abs(capture.get(cv2.CAP_PROP_FPS) - fps) > 1e-4:
                    raise ValueError(f"Source fps mismatch: {kind}/{view}")
                captures[kind, view] = capture
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        projection_audit = camera_projection(renderer, model, report)
        (directory / "evidence/camera_projection.json").write_text(json.dumps(projection_audit, indent=2))
        if max(value["max_projection_error"] for value in projection_audit.values()) > 1e-5:
            raise ValueError("Camera projection mismatch; see evidence/camera_projection.json")
        try:
            if not args.preview:
                streams = {view: writer(directory / "videos" / (view + ".mp4"), width, height, fps) for view in metrics}
                if captures:
                    grid_stream = writer(directory / "comparison_9_views.mp4", grid_width, grid_height, fps)
            for index in sample_indices if args.preview else range(report["frames"]):
                apply_frame(model, data, replay, mocap_ids, index)
                max_pose_error = max(max_pose_error, float(np.max(np.abs(data.xpos[body_ids] - replay["poses"][index, :, :3]))),
                    float(np.max(1 - np.abs(np.sum(data.xquat[body_ids] * replay["poses"][index, :, 3:], axis=1)))))
                rows = [[], [], []]
                for view in metrics:
                    renderer.update_scene(data, camera=view)
                    for geom in renderer.scene.geoms[:renderer.scene.ngeom]:
                        if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and geom.objid in per_view_geoms[view]:
                            geom.rgba[3] = 0
                    rgb = renderer.render().copy()
                    metrics[view]["std_min"] = min(metrics[view]["std_min"], float(rgb.std()))
                    if view in previous:
                        metrics[view]["motion_mean_absolute_changes"].append(float(np.abs(rgb.astype(float) - previous[view]).mean()))
                    previous[view] = rgb.astype(float)
                    if view in streams:
                        streams[view].send(rgb)
                    if index in sample_indices:
                        cv2.imwrite(str(directory / "evidence" / f"{view}_{index:06d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                    rows[2].append(rgb)
                    for row, kind in enumerate(("real_rgb", "sim_rgb")):
                        if (kind, view) not in captures:
                            continue
                        capture = captures[kind, view]
                        if args.preview:
                            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                        valid, frame = capture.read()
                        if not valid or frame.shape[:2] != (height, width):
                            raise ValueError(f"Missing or wrong-sized source frame {kind}/{view}/{index}")
                        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        rows[row].append(frame)
                        if kind == "sim_rgb":
                            metrics[view]["pixel_mae_sum"] += float(np.abs(frame.astype(float) - rgb).mean())
                            metrics[view]["frame_count"] += 1
                if captures:
                    canvas = np.full((grid_height, grid_width, 3), 24, dtype=np.uint8)
                    cv2.putText(canvas, f"{report['task']} | frame {index} | {index / fps:.2f}s | Front / Left / Right", (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
                    source_label = "BLENDER SOURCE: " + ("FAILED DIAGNOSTIC" if source_status == "failed" else source_status)
                    if report["task"] == "PourWater":
                        source_label += " (legacy output, simplified robot)"
                    labels = ["REAL", source_label, "MUJOCO KINEMATIC REPLAY (not a new physics simulation)"]
                    for row in range(3):
                        y = 28 + row * (height + 28)
                        cv2.putText(canvas, labels[row], (10, y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
                        canvas[y + 28:y + 28 + height] = np.concatenate(rows[row], axis=1)
                    if grid_stream:
                        grid_stream.send(canvas)
                    if index in sample_indices:
                        cv2.imwrite(str(directory / "evidence" / f"comparison_{index:06d}.jpg"), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
                if index % 150 == 0:
                    print("RENDERED", report["task"], index, "/", report["frames"], flush=True)
        finally:
            for stream in streams.values():
                stream.close()
            if grid_stream:
                grid_stream.close()
            for capture in captures.values():
                capture.release()
    mujoco.mj_saveModel(model, str(directory / "model.mjb"), None)
    for record in metrics.values():
        record["blender_mujoco_pixel_mae"] = record.pop("pixel_mae_sum") / max(1, record["frame_count"])
        motion = record.pop("motion_mean_absolute_changes")
        record["mean_motion"] = float(np.mean(motion)) if motion else 0.0
        record["max_motion"] = max(motion, default=0.0)
    result = {"task": report["task"], "mode": "kinematic_replay", "independent_mujoco_physics": False,
              "mujoco_version": mujoco.__version__, "preview": args.preview,
              "rendered_frames_per_view": len(sample_indices) if args.preview else report["frames"],
              "source_task_status": source_status if args.source_artifacts else "unknown",
              "max_pose_error": max_pose_error, "camera_projection": projection_audit, "views": metrics,
              "bodies": model.nbody, "meshes": model.nmesh, "mesh_vertices": model.nmeshvert,
              "mesh_triangles": model.nmeshface, "geoms": model.ngeom,
              "limitations": report["limitations"]}
    (directory / ("preview_report.json" if args.preview else "migration_report.json")).write_text(json.dumps(result, indent=2))
    print("REPLAY_COMPLETE", report["task"], "preview" if args.preview else "full", flush=True)


if __name__ == "__main__":
    main()
