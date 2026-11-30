"""Render synchronized three-camera ARX evidence and privileged curves to MP4.

Existing recordings are read without modification. Legacy distances retain their
original first-finger reference; the video explicitly identifies that geometry.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw
import imageio_ffmpeg
import numpy as np


def _discover_attempts(root: Path) -> list[Path]:
    """Return every recorded attempt below a campaign/state directory.

    Baseline rollouts live in ``attempts/`` while same-seed and shadow-gate
    rollouts live several levels down in ``candidates/*/gates``.  Discovery
    must include both: each manifest covers the complete recorded episode,
    including frames after an interrupted Zeva call.
    """
    return [
        path.parent
        for path in sorted(root.rglob("visual-timestep-manifest.json"))
        if path.parent.name.startswith("attempt-")
    ]


def _project_world_origins(attempt: Path, rows: dict[int, dict], steps: list[int]):
    """Project diagnostic origins and active foam-pad collision boxes."""
    trial_path = attempt / "private/trial.json"
    if not trial_path.is_file():
        return {}
    trial = json.loads(trial_path.read_text())
    environment = trial["environment"]
    from robots.arx.environment import ArxMujocoEnv
    import mujoco

    env = ArxMujocoEnv(
        prepared_scene_bundle=environment["scene"],
        mapping_path=environment["mapping"],
        task_manifest=environment["task"],
        camera_names={name: name for name in ("front_rgb", "left_rgb", "right_rgb")},
    )
    result = {}
    try:
        for step in steps:
            state = rows[step].get("joint_summary", {}).get("normalized", {})
            for channel, joint_ids in enumerate(env._joint_ids):
                if not joint_ids:
                    continue
                value = float(state.get(f"joint_{channel}", env.task.start_state[channel]))
                if channel in (6, 13):
                    value = env.mapping.hardware_gripper_to_finger(channel, value, tolerance=0.1)
                for joint_id in joint_ids:
                    env.data.qpos[env.model.jnt_qposadr[joint_id]] = value
            mujoco.mj_forward(env.model, env.data)
            selected = rows[step]["selected"]
            geometry_center = env.privileged_observation().selected["target"]["position_m"]
            origins = {
                "G": np.asarray(selected["gripper_midpoint_position_m"], dtype=float),
                "T": np.asarray(geometry_center, dtype=float),
            }
            foam_geoms = []
            for name, label in (
                ("c_experimental_foam_contact", "pad A"),
                ("c_experimental_foam_contact_001", "pad B"),
            ):
                geom_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, name)
                if geom_id >= 0:
                    center = np.asarray(env.data.geom_xpos[geom_id], dtype=float)
                    rotation = np.asarray(env.data.geom_xmat[geom_id], dtype=float).reshape(3, 3)
                    size = np.asarray(env.model.geom_size[geom_id, :3], dtype=float)
                    corners = [center + rotation @ (size * np.asarray(signs, dtype=float))
                               for signs in np.ndindex(2, 2, 2)]
                    foam_geoms.append((label, corners))
            projected = {}
            for camera in ("front_rgb", "left_rgb", "right_rgb"):
                camera_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
                position = env.data.cam_xpos[camera_id]
                rotation = env.data.cam_xmat[camera_id].reshape(3, 3)
                focal = 0.5 * 240 / np.tan(np.deg2rad(env.model.cam_fovy[camera_id]) / 2)
                points = {}
                for label, world in origins.items():
                    local = rotation.T @ (world - position)
                    if local[2] < -1e-6:
                        points[label] = (
                            float(160 + focal * local[0] / -local[2]),
                            float(120 - focal * local[1] / -local[2]),
                        )
                pads = []
                for label, corners in foam_geoms:
                    pixels = []
                    for world in corners:
                        local = rotation.T @ (world - position)
                        pixels.append(None if local[2] >= -1e-6 else (
                            float(160 + focal * local[0] / -local[2]),
                            float(120 - focal * local[1] / -local[2]),
                        ))
                    pads.append((label, pixels))
                projected[camera] = {"points": points, "pads": pads}
            result[step] = projected
    finally:
        env.close()
    return result


def render(attempt: Path, output: Path, fps: float, *, reconstruct_overlays: bool = False) -> None:
    manifest = json.loads((attempt / "visual-timestep-manifest.json").read_text())
    rows = {int(r["step_index"]): r["privileged"] for r in
            (json.loads(line) for line in (attempt / "privileged_observations.jsonl").read_text().splitlines() if line.strip())}
    # Correct legacy inverted flags in memory only; preserve immutable evidence.
    for row in rows.values():
        interaction = row["interaction"]
        if interaction.get("gripper_closed_convention") != "one_when_closed_v1":
            interaction["gripper_closed"] = not bool(interaction["gripper_closed"])
    frames = sorted(manifest["timesteps"], key=lambda item: int(item["step_index"]))
    if not frames or any(int(frame["step_index"]) not in rows for frame in frames):
        raise ValueError(f"Missing synchronized privileged observations: {attempt}")
    times = [float(rows[int(f["step_index"])]["simulation"]["time_s"]) for f in frames]
    origin = times[0]
    times = [t - origin for t in times]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Simulation timestamps must increase strictly")
    specs = [("target-gripper distance (m)", "selected", "target_gripper_distance_m"),
             ("target-gripper dx world (m)", "selected", "target_gripper_delta_x_m"),
             ("target-gripper dy world (m)", "selected", "target_gripper_delta_y_m"),
             ("target-gripper dz world (m)", "selected", "target_gripper_delta_z_m"),
             ("grasped (bilateral contact)", "interaction", "grasped"),
             ("gripper closed", "interaction", "gripper_closed"),
             ("gripper contact (either finger)", "interaction", "gripper_contact"),
             ("lift from initial height (m)", "interaction", "lift_m")]
    specs = [spec for spec in specs if spec[2] in rows[int(frames[0]["step_index"])][spec[1]]]
    values = [[float(rows[int(f["step_index"])][section][key]) for f in frames]
              for _, section, key in specs]
    prm_path = attempt / "prm_scores.json"
    if prm_path.is_file():
        payload = json.loads(prm_path.read_text())
        if payload.get("schema_version") != "arx.prm_scores.v1":
            raise ValueError(f"Unsupported PRM score schema: {attempt}")
        prm = {(int(item["step_index"]), item["observation_id"]): item
               for item in payload.get("rows", [])}
        if len(prm) != len(payload.get("rows", [])):
            raise ValueError(f"Duplicate PRM score identities: {attempt}")
        prm_values = []
        for frame in frames:
            item = prm.get((int(frame["step_index"]), frame["observation_id"]))
            prm_values.append(float(item["value"]) if item and item.get("valid") is True else None)
        if any(value is not None for value in prm_values):
            specs.append(("PRM delta (signed progress)", "prm", "delta"))
            values.append(prm_values)
    projections = _project_world_origins(
        attempt, rows, [int(frame["step_index"]) for frame in frames]
    ) if reconstruct_overlays else {}
    # Tool-call indices are not simulator observation indices.  A Zeva call
    # numbered ``step_index=6`` can generate observations obs-96..obs-109;
    # labeling frame 6 therefore hides the critic/recovery at the end of the
    # episode.  Build labels from the event journal's observation ranges.
    tools = {}
    def _obs_number(value):
        try:
            return int(str(value).split("-")[-1])
        except (TypeError, ValueError):
            return None

    events_dir = attempt / "events"
    if events_dir.is_dir():
        for path in sorted(events_dir.glob("*.json")):
            item = json.loads(path.read_text())
            payload = item.get("payload", {})
            if item.get("kind") != "tool_result":
                continue
            tool = str(payload.get("tool", "unknown"))
            before = _obs_number(payload.get("observation_id_before"))
            after = _obs_number(payload.get("observation_id_after"))
            if before is not None and after is not None:
                # The result's after-observation is the final frame produced
                # by the call; include both endpoints for interrupted calls.
                for step in range(before, after + 1):
                    tools[step] = tool
    tools_path = attempt / "trajectory/tools.jsonl"
    if tools_path.is_file():
        for line in tools_path.read_text().splitlines():
            if line.strip():
                item = json.loads(line)
                # Only use the compact journal as a fallback for frames not
                # covered by observation-aligned event ranges.
                step = int(item["step_index"])
                tools.setdefault(step, str(item.get("tool", "unknown")))
    critic_by_step = {}
    if events_dir.is_dir():
        for path in events_dir.glob("*.json"):
            item = json.loads(path.read_text())
            if item.get("kind") != "critic_assessment":
                continue
            assessment = item.get("payload", {}).get("assessment", {})
            step = _obs_number(assessment.get("observation_id"))
            if step is not None:
                critic_by_step[step] = str(assessment.get("status", "unknown"))
    width, height = 960, 330 + len(specs) * 94
    background = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(background)
    reference = rows[int(frames[0]["step_index"])]["selected"].get("distance_reference", "legacy first-finger body origin")
    draw.text((12, 265), f"Distance reference: {reference}; time: simulator seconds", fill="black")
    duration = max(times[-1], 1e-6)
    points = []
    def line_segments(curve, stop=None, *, valid_only=False):
        """Return contiguous curve segments, preserving gaps for invalid PRM outputs."""
        if valid_only:
            selected = [point for point in curve[:stop] if point is not None]
            return [selected] if len(selected) > 1 else []
        result, current = [], []
        for point in curve[:stop]:
            if point is None:
                if len(current) > 1:
                    result.append(current)
                current = []
            else:
                current.append(point)
        if len(current) > 1:
            result.append(current)
        return result

    for index, ((title, _, _), series) in enumerate(zip(specs, values)):
        top = 310 + index * 94
        binary = title in {"grasped (bilateral contact)", "gripper closed", "gripper contact (either finger)"}
        finite = [value for value in series if value is not None and np.isfinite(value)]
        if not finite:
            raise ValueError(f"Feature has no finite values: {title}")
        lo, hi = (0.0, 1.0) if binary else (min(0.0, min(finite)), max(finite))
        hi = max(hi, lo + 0.001)
        draw.text((12, top - 18), title, fill="black")
        draw.text((12, top + 2), f"{hi:.3f}", fill="black")
        draw.text((12, top + 49), f"{lo:.3f}", fill="black")
        draw.rectangle((80, top, 940, top + 60), outline="#bbbbbb")
        curve = [(80 + 860 * t / duration, top + 60 - 60 * (v - lo) / (hi - lo))
                 if v is not None and np.isfinite(v) else None for t, v in zip(times, series)]
        for segment in line_segments(curve, valid_only=title.startswith("PRM delta")):
            draw.line(segment, fill="#dddddd", width=1)
        if title.startswith("PRM delta"):
            for point in curve:
                if point is not None:
                    draw.ellipse((point[0] - 2, point[1] - 2, point[0] + 2, point[1] + 2), fill="#aaaaaa")
        points.append(curve)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    # Sample by simulation time, so irregular action durations remain aligned.
    cursor = 0
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        try:
            for video_index in range(int(duration * fps) + 1):
                time_s = video_index / fps
                while cursor + 1 < len(frames) and times[cursor + 1] <= time_s:
                    cursor += 1
                canvas = background.copy()
                painter = ImageDraw.Draw(canvas)
                step = int(frames[cursor]["step_index"])
                views = {v["camera"]: v for v in frames[cursor]["views"]}
                for view_index, camera in enumerate(("front_rgb", "left_rgb", "right_rgb")):
                    with Image.open(attempt / views[camera]["path"]) as image:
                        canvas.paste(image.convert("RGB").resize((320, 240)), (view_index * 320, 20))
                    painter.text((view_index * 320 + 8, 3), camera, fill="black")
                    camera_projection = projections.get(step, {}).get(camera, {})
                    for label, point in camera_projection.get("points", {}).items():
                        x, y = point[0] + view_index * 320, point[1] + 20
                        if view_index * 320 <= x < (view_index + 1) * 320 and 20 <= y < 260:
                            painter.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#e00000", outline="white", width=1)
                            painter.text((x + 7, y - 7), label, fill="#e00000", stroke_width=1, stroke_fill="white")
                    # Box-corner ordering follows np.ndindex(2, 2, 2). Connect
                    # corners that differ in exactly one sign bit.
                    edges = ((0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
                             (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7))
                    colors = {"pad A": "#00d8ff", "pad B": "#ff9d00"}
                    for label, pixels in camera_projection.get("pads", []):
                        color = colors[label]
                        for first, second in edges:
                            if pixels[first] is not None and pixels[second] is not None:
                                a = (pixels[first][0] + view_index * 320, pixels[first][1] + 20)
                                b = (pixels[second][0] + view_index * 320, pixels[second][1] + 20)
                                painter.line((a, b), fill=color, width=2)
                        visible = [point for point in pixels if point is not None]
                        if visible:
                            x = sum(point[0] for point in visible) / len(visible) + view_index * 320
                            y = sum(point[1] for point in visible) / len(visible) + 20
                            painter.text((x + 4, y + 4), label, fill=color,
                                         stroke_width=1, stroke_fill="black")
                interaction = rows[step].get("interaction", {})
                execution_stage = interaction.get("stage", "unknown")
                tool = tools.get(step, "idle/observation")
                critic = critic_by_step.get(step, "not assessed")
                fired = critic not in {"clear", "not assessed"}
                painter.text((12, 276), f"step {step}    t={times[cursor]:.3f}s", fill="black")
                painter.text((270, 276), f"stage: {execution_stage}    tool: {tool}", fill="#2458bd")
                painter.text((715, 276), f"critic: {critic}" + (" FIRED" if fired else ""),
                             fill="#cc3333" if fired else "#333333")
                for index, curve in enumerate(points):
                    for segment in line_segments(curve, cursor + 1,
                                                 valid_only=specs[index][0].startswith("PRM delta")):
                        painter.line(segment, fill="#2458bd", width=2)
                    if specs[index][0].startswith("PRM delta"):
                        for historic in curve[:cursor + 1]:
                            if historic is not None:
                                painter.ellipse((historic[0] - 2, historic[1] - 2,
                                                 historic[0] + 2, historic[1] + 2), fill="#2458bd")
                    point = curve[cursor]
                    x = 80 + 860 * times[cursor] / duration
                    painter.line((x, 310 + index * 94, x, 370 + index * 94), fill="#cc3333")
                    if point is not None:
                        _, y = point
                        painter.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#cc3333")
                    value = values[index][cursor]
                    label = "N/A" if value is None else f"{value:.4f}"
                    painter.text((760, 292 + index * 94), f"value={label}", fill="black")
                encoder.stdin.write(canvas.tobytes())
        finally:
            encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError(f"Video encoding failed: {output}")
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--attempt", type=Path)
    source.add_argument("--campaign-root", type=Path, help="Campaign directory or its state directory")
    source.add_argument("--trial-config", type=Path, help="Start a fresh rollout from a privileged Trial config")
    parser.add_argument("--fresh-output", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=15)
    parser.add_argument("--reconstruct-mujoco-overlays", action="store_true",
                        help="Opt in to legacy MuJoCo geometry overlays; only for MuJoCo recordings")
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("--fps must be positive")
    if args.trial_config:
        if not args.fresh_output:
            parser.error("--trial-config requires --fresh-output (new directory)")
        subprocess.run([sys.executable, str(Path(__file__).with_name("run_arx_evolution_rollout.py")), "--trial-config", str(args.trial_config), "--output", str(args.fresh_output)], check=True)
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from robots.arx.trajectory_recorder import record_public_trajectory
        record_public_trajectory(args.fresh_output)
        attempts = [args.fresh_output]
    elif args.attempt:
        attempts = [args.attempt]
        root = args.attempt.parent
    else:
        root = args.campaign_root
        if (root / "state").is_dir():
            root = root / "state"
        # A campaign has two kinds of recorded episodes: the baseline attempts
        # directly below ``state/attempts`` and candidate gate attempts nested
        # below ``state/candidates/*/gates/...``.  The old shallow glob only
        # found the former, which made rendered videos appear to stop at the
        # Zeva portion even though the candidate's recorder had frames for the
        # critic interruption, recovery tool, and finish call.
        attempts = _discover_attempts(root)
    if not attempts:
        parser.error("No recorded rollout attempts found")
    for attempt in attempts:
        # Include enough of the relative path to keep baseline and candidate
        # gate attempts distinct while retaining readable filenames.
        try:
            relative = attempt.relative_to(root)
            # A direct --attempt makes the relative path merely `attempt-000`,
            # which collides across logical rollouts rendered to one directory.
            stem = (f"{attempt.parent.name}-{attempt.name}" if args.attempt
                    else "-".join(relative.parts))
        except ValueError:
            stem = f"{attempt.parent.name}-{attempt.name}"
        safe_stem = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in stem)
        render(attempt, args.output_dir / f"{safe_stem}.mp4", args.fps,
               reconstruct_overlays=args.reconstruct_mujoco_overlays)


if __name__ == "__main__":
    main()
