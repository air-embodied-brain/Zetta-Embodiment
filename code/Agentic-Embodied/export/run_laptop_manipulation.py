"""Run the laptop motion test using only export modules and episode inputs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from export.session import ManipulationSession
from export.side_view import SideFrontObserver
from export.tools import ManipulationTools
from export.video import ThreeViewRecorder


def laptop_manipulation(session, recorder, side_recorder, side_view, tools):
    import numpy as np
    from scipy.spatial.transform import Rotation

    def body_pose(name):
        view = session.robot._articulation_view
        names = list(view.body_names)
        poses = np.asarray(view._physics_view.get_link_transforms()).reshape(-1, len(names), 7)
        return poses[0, names.index(name)].copy()

    initial = body_pose("right_link16")
    base = body_pose("base_link")
    world_from_base = Rotation.from_quat(base[3:]).as_matrix() @ np.diag([-1., -1., 1.])
    observation = session.observe()
    recorder.append(observation)
    side_recorder.append({"rgb": {"side_front_rgb": side_view.capture()}})

    def capture(_observation):
        recorder.append(session.observe())
        side_recorder.append({"rgb": {"side_front_rgb": side_view.capture()}})

    result = tools.move_eef(
        (0.10, 0.0, 0.10), (-math.pi / 4, 0.0, 0.0), frame="base",
        speed_m_s=0.03, close_gripper=True, capture=capture)
    for _ in range(10):
        session.step(session._last_command, observe=False)
        recorder.append(session.observe())
        side_recorder.append({"rgb": {"side_front_rgb": side_view.capture()}})
    final = body_pose("right_link16")
    rotation_world = (Rotation.from_quat(final[3:]) * Rotation.from_quat(initial[3:]).inv()).as_rotvec()
    result.update({"requested_translation_base_m": [0.1, 0, 0.1],
                   "requested_rotation_base_rotvec_rad": [-math.pi/4, 0, 0],
                   "measured_translation_base_m": (world_from_base.T @ (final[:3] - initial[:3])).tolist(),
                   "measured_rotation_base_rotvec_deg": np.degrees(world_from_base.T @ rotation_world).tolist(),
                   "frame": "base", "speed_m_s": 0.03,
                   "evaluation": session.evaluate()})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("laptop_three_view.mp4"))
    parser.add_argument("--gpu", default="2")
    args = parser.parse_args()
    import os
    os.environ["ARX_ISAAC_GPU"] = args.gpu
    recorder = ThreeViewRecorder(args.output, fps=20)
    side_output = args.output.with_name(args.output.stem.replace("three_view", "side_front") + args.output.suffix)
    side_recorder = ThreeViewRecorder(side_output, fps=20, views=("side_front_rgb",))
    session = ManipulationSession(args.episode)
    result = None
    failure = None
    try:
        session.start()
        side_view = SideFrontObserver(session)
        tools = ManipulationTools.from_session(session)
        result = laptop_manipulation(session, recorder, side_recorder, side_view, tools)
    except BaseException as exc:
        failure = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        recorder.close()
        side_recorder.close()
        report = {"status": "failed" if failure else "completed",
                  "video": str(args.output.resolve()), "frames": recorder.frame_count,
                  "side_front_video": str(side_output.resolve()),
                  "side_front_frames": side_recorder.frame_count,
                  "side_front_camera": getattr(locals().get("side_view"), "camera", None),
                  "result": result, "failure": failure}
        args.output.with_suffix(".json").write_text(json.dumps(report, indent=2, default=str) + "\n")
        print(json.dumps(report, indent=2, default=str), flush=True)
        session.close()


if __name__ == "__main__":
    main()
