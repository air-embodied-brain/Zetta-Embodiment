#!/usr/bin/env python3
"""Render the simulated robot and predicted/simulated laptop points."""
import json
from pathlib import Path

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "runs/close-computer-room-v2/artifacts"
ROLLOUT = Path(
    "/opt/zetta-rsr/code/Agentic-Embodied/real_rollouts/close_computer/"
    "CloseLaptop-episode009-foundationpose-20261023/poses/trajectory.jsonl"
)
OUTPUT = ROOT / "runs/close-computer-room-v2/laptop-pose-comparison.svg"


def median_prediction():
    poses = []
    for line in ROLLOUT.open():
        obj = json.loads(line)["objects"][0]
        pose = obj.get("base_poses")
        if obj["valid"] and pose and pose["right_r5_base_link"]["valid"]:
            p = np.asarray(pose["right_r5_base_link"]["position_m"])
            poses.append(p * [1, -1, -1])
    return np.median(np.asarray(poses), axis=0), len(poses)


def svg_view(name, x_index, y_index, bounds, origin, robot_segments, sim, real, dims):
    x0, y0, width, height = dims
    xmin, xmax, ymin, ymax = bounds

    def xy(point):
        x = x0 + (point[x_index] - xmin) / (xmax - xmin) * width
        y = y0 + height - (point[y_index] - ymin) / (ymax - ymin) * height
        return x, y

    out = [f'<text x="{x0}" y="{y0 - 16}" class="view">{name}</text>']
    out.append(f'<rect x="{x0}" y="{y0}" width="{width}" height="{height}" class="frame"/>')
    for a, b in robot_segments:
        x1, y1 = xy(a)
        x2, y2 = xy(b)
        out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="robot"/>')
    ox, oy = xy(origin)
    out.append(f'<circle cx="{ox:.1f}" cy="{oy:.1f}" r="4" class="origin"/>')
    for point, cls, label in [(sim, "sim", "Simulation"), (real, "real", "Real prediction")]:
        x, y = xy(point)
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9" class="{cls}"/>')
        out.append(f'<text x="{x + 12:.1f}" y="{y - 8:.1f}" class="label">{label}</text>')
    out.append(f'<text x="{x0 + width / 2:.1f}" y="{y0 + height + 25}" text-anchor="middle" class="axis">axis {"XYZ"[x_index]} (m)</text>')
    out.append(f'<text x="{x0 - 32}" y="{y0 + height / 2:.1f}" text-anchor="middle" class="axis" transform="rotate(-90 {x0 - 32} {y0 + height / 2:.1f})">axis {"XYZ"[y_index]} (m)</text>')
    return "\n".join(out)


def main():
    model = mujoco.MjModel.from_xml_path(str(ARTIFACTS / "model.xml"))
    data = mujoco.MjData(model)
    task = json.loads((ARTIFACTS / "task.yaml").read_text())
    for name, value in task["robot_initial_joint_positions"].items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        data.qpos[model.jnt_qposadr[jid]] = value
    mujoco.mj_forward(model, data)

    right_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_base_link")
    right_rotation = data.xmat[right_id].reshape(3, 3)
    right_position = data.xpos[right_id]

    def to_right(point):
        return right_rotation.T @ (point - right_position)

    segments = []
    for jid in range(1, model.njnt):
        child = model.jnt_bodyid[jid]
        parent = model.body_parentid[child]
        if child == 0 or parent == 0:
            continue
        a, b = to_right(data.xpos[parent]), to_right(data.xpos[child])
        if np.linalg.norm(a - b) > 1e-6:
            segments.append((a, b))

    sim = np.array([.502051301, -.209739983, .145773692])
    real, count = median_prediction()
    origin = np.zeros(3)
    bounds_xy = (-.75, .75, -.72, .72)
    bounds_xz = (-.75, .75, -.62, .72)
    width, height = 620, 460
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="650" viewBox="0 0 1320 650">',
           '<style>text{font-family:Arial,sans-serif;fill:#202124}.title{font-size:23px;font-weight:700}.sub{font-size:14px;fill:#555}.view{font-size:17px;font-weight:700}.axis{font-size:13px;fill:#555}.label{font-size:14px;font-weight:700}.frame{fill:#fbfcfd;stroke:#c6cbd1;stroke-width:1}.robot{stroke:#586775;stroke-width:4;stroke-linecap:round}.origin{fill:#fff;stroke:#111;stroke-width:2}.sim{fill:#e5484d;stroke:#fff;stroke-width:2}.real{fill:#198754;stroke:#fff;stroke-width:2}</style>',
           '<text x="36" y="38" class="title">Laptop base: simulation vs real rollout prediction</text>',
           f'<text x="36" y="64" class="sub">Robot shown in simulation right-arm-base frame; real point uses (x, -y, -z) conversion. Median of {count} valid predictions.</text>']
    svg.append(svg_view("Top view (X-Y)", 0, 1, bounds_xy, origin, segments, sim, real, (48, 115, width, height)))
    svg.append(svg_view("Side view (X-Z)", 0, 2, bounds_xz, origin, segments, sim, real, (700, 115, width, height)))
    delta = sim - real
    svg.append(f'<text x="48" y="625" class="sub">Simulation minus prediction: ({delta[0] * 100:.1f}, {delta[1] * 100:.1f}, {delta[2] * 100:.1f}) cm; distance {np.linalg.norm(delta) * 100:.1f} cm.</text>')
    svg.append('<text x="700" y="625" class="sub">Pose points only; orientation comparison remains unresolved.</text></svg>')
    OUTPUT.write_text("\n".join(svg))
    print(OUTPUT)


if __name__ == "__main__":
    main()
