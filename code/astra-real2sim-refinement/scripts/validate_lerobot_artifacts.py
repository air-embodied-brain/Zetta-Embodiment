"""Independent source/video/FK gate; task-specific physics still needs review."""

import json
import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import pybullet as bullet

def robot_assets():
    value = os.environ.get("MODELING_ROBOT_ASSETS")
    if not value:
        raise ValueError("Set MODELING_ROBOT_ASSETS to the X5A directory containing urdf/ and meshes/")
    return Path(value).expanduser().resolve()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def validate_video(path, count, fps, size, original=None, source_start=0):
    source = av.open(str(original)) if original else None
    try:
        originals = source.decode(video=0) if source else None
        if originals:
            for _ in range(source_start):
                next(originals)
        seen = 0
        nonblank = 0
        with av.open(str(path)) as media:
            for index, frame in enumerate(media.decode(video=0)):
                check((frame.width, frame.height) == size, f"Resolution mismatch: {path}")
                check(frame.pts is not None and abs(float(frame.pts * frame.time_base) - index / fps) < 1e-4,
                      f"Frame timestamp mismatch: {path}, frame {index}")
                pixels = frame.to_ndarray(format="rgb24")
                nonblank += pixels.std() > 1
                if originals:
                    expected = next(originals).to_ndarray(format="rgb24")
                    check(np.array_equal(pixels, expected), f"Real RGB differs from source: {path}, frame {index}")
                seen += 1
        check(seen == count, f"Wrong decoded frame count: {path}: {seen} != {count}")
        check(nonblank >= count * 0.95, f"Blank video frames: {path}")
        return {"frames": seen, "nonblank_frames": int(nonblank), "source_rgb_equal": bool(source)}
    finally:
        if source:
            source.close()


def expected_fk(bindings, states, directory):
    source = robot_assets() / "urdf/X5A.urdf"
    tree = ET.parse(source)
    for mesh in tree.findall(".//mesh"):
        mesh.set("filename", str(robot_assets() / mesh.get("filename").split("X5A/")[-1]))
    urdf = directory / "audit.urdf"
    tree.write(urdf)
    bullet.connect(bullet.DIRECT)
    expected = {}
    try:
        robot = bullet.loadURDF(str(urdf), useFixedBase=True)
        joints = {bullet.getJointInfo(robot, i)[1].decode(): i for i in range(bullet.getNumJoints(robot))}
        for arm in bindings["arms"]:
            check(arm["name"] in {"left", "right"}, "Unknown arm name")
            columns = list(range(0, 6)) if arm["name"] == "left" else list(range(7, 13))
            check(arm["state_columns"] == columns, "Unexpected measured state mapping")
            q = states[:, columns]
            measured = not np.allclose(q, 0, atol=1e-9)
            check(arm["telemetry"] == ("measured" if measured else "estimated"),
                  "Telemetry classification does not match source")
            if not measured:
                continue
            poses = np.zeros((len(q), 6, 4, 4))
            for f, values in enumerate(q):
                for j, value in enumerate(values, 1):
                    bullet.resetJointState(robot, joints[f"joint{j}"], float(value))
                for j in range(1, 7):
                    state = bullet.getLinkState(robot, joints[f"joint{j}"], computeForwardKinematics=True)
                    poses[f, j - 1] = np.eye(4)
                    poses[f, j - 1, :3, :3] = np.array(bullet.getMatrixFromQuaternion(state[5])).reshape(3, 3)
                    poses[f, j - 1, :3, 3] = state[4]
            expected[arm["name"]] = poses
    finally:
        bullet.disconnect()
    check(bool(expected), "No measured arm in robot bindings")
    path = directory / "fk.npz"
    np.savez_compressed(path, **expected)
    return path


def main():
    artifacts = Path(os.environ["MODELING_ARTIFACT_DIR"])
    inputs = Path(os.environ["MODELING_INPUT_DIR"])
    episode = int(os.environ["MODELING_EPISODE"])
    info = json.loads((inputs / "meta/info.json").read_text())
    table = pq.read_table(inputs / "meta/episodes/chunk-000/file-000.parquet", filters=[("episode_index", "=", episode)])
    meta = table.to_pylist()[0]
    count, fps = int(meta["length"]), float(info["fps"])
    bindings = json.loads((artifacts / "robot_bindings.json").read_text())
    names = [arm["name"] for arm in bindings["arms"]]
    check(bool(names) and len(names) == len(set(names)), "Duplicate or absent arm bindings")
    report = {"independent": True, "videos": {}, "limits": "Geometry/FK/video checks do not certify event physics or image calibration accuracy."}
    for view in ("front", "left", "right"):
        key = f"observation.images.{view}_rgb"
        prefix = f"videos/{key}/"
        video = inputs / "videos" / key / f"chunk-{int(meta[prefix + 'chunk_index']):03d}" / f"file-{int(meta[prefix + 'file_index']):03d}.mp4"
        source_start = round(float(meta[prefix + "from_timestamp"]) * fps)
        shape = info["features"][key]["shape"]
        for kind in ("real_rgb", "sim_rgb"):
            name = f"{kind}/{view}.mp4"
            report["videos"][name] = validate_video(artifacts / name, count, fps,
                (shape[1], shape[0]), video if kind == "real_rgb" else None, source_start)
    states_table = pq.read_table(inputs / "data/chunk-000/file-000.parquet", filters=[("episode_index", "=", episode)])
    states_table = states_table.sort_by([("frame_index", "ascending")])
    states = np.array(states_table["observation.state"].to_pylist())
    check(len(states) == count and np.isfinite(states).all(), "Invalid episode state samples")
    with tempfile.TemporaryDirectory(prefix="model-audit-") as temp:
        directory = Path(temp)
        fk = expected_fk(bindings, states, directory)
        command = [os.environ.get("BLENDER_BIN", "blender"), "-b", str(artifacts / "scene.blend"),
                   "--threads", "8", "--python-exit-code", "1", "--python",
                   str(Path(__file__).with_name("audit_blender_scene.py")), "--",
                   str(artifacts / "robot_bindings.json"), str(fk), str(count), str(robot_assets())]
        subprocess.run(command, check=True, timeout=900)
    (artifacts / "independent_validation.json").write_text(json.dumps(report, indent=2))
    print("INDEPENDENT_ASSET_VIDEO_FK_GATE_PASSED")


if __name__ == "__main__":
    main()
