"""Extract camera geometry without rendering or advancing scene physics."""
from pathlib import Path
import argparse
import hashlib
import json

import mujoco
import numpy as np


def transform(rotation, position):
    value = np.eye(4)
    value[:3, :3] = np.asarray(rotation).reshape(3, 3)
    value[:3, 3] = position
    return value


def pose(value):
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, value[:3, :3].copy().ravel())
    return {"position_m": value[:3, 3].tolist(), "quaternion_wxyz": quat.tolist(),
            "T_world_from_frame": value.tolist(), "T_frame_from_world": np.linalg.inv(value).tolist()}


def extract(path, width, height, restore):
    model = mujoco.MjModel.from_xml_path(str(path.resolve()))
    data = mujoco.MjData(model)
    if restore:
        key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "episode_initial_state")
        if key < 0:
            raise ValueError(f"Missing initial keyframe: {path}")
        mujoco.mj_resetDataKeyframe(model, data, key)
    mujoco.mj_forward(model, data)
    bases = {name: pose(transform(data.body(name).xmat, data.body(name).xpos))
             for name in ("right_base_link", "left_base_link")}
    cameras = {}
    optical_basis = np.diag([1., -1., -1., 1.])
    for cid in range(model.ncam):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, cid)
        body = int(model.cam_bodyid[cid])
        parent = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body)
        world = transform(data.cam_xmat[cid], data.cam_xpos[cid])
        local = np.linalg.inv(transform(data.xmat[body], data.xpos[body])) @ world
        fovy = float(model.cam_fovy[cid])
        focal = height / (2 * np.tan(np.deg2rad(fovy) / 2))
        cameras[name] = {
            "parent_body": parent, "mode_id": int(model.cam_mode[cid]),
            "intrinsics": {"width": width, "height": height,
                "vertical_fov_deg": fovy,
                "horizontal_fov_deg": float(np.rad2deg(2*np.arctan(width/(2*focal)))),
                "K": [[float(focal), 0, width/2], [0, float(focal), height/2], [0, 0, 1]],
                "projection": "pinhole", "distortion_model": "none", "distortion_coefficients": []},
            "mujoco_frame": pose(world), "optical_frame": pose(world @ optical_basis),
            "T_parent_from_mujoco_camera": local.tolist(),
            "T_parent_from_optical_camera": (local @ optical_basis).tolist(),
            "xml_local_position_m": model.cam_pos[cid].tolist(),
            "xml_local_quaternion_wxyz": model.cam_quat[cid].tolist(),
        }
        assert np.allclose(world[:3, :3].T @ world[:3, :3], np.eye(3), atol=1e-10)
        for frame in ("mujoco_frame", "optical_frame"):
            p = cameras[name][frame]
            assert np.allclose(np.array(p["T_world_from_frame"]) @ p["T_frame_from_world"], np.eye(4))
    return {"source_xml": path.as_posix(), "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "initialization": "episode_initial_state keyframe" if restore else "MjData default qpos0",
            "time_s": float(data.time), "qpos": data.qpos.tolist(), "qvel": data.qvel.tolist(),
            "robot_bases": bases, "cameras": cameras,
            "render_clipping_m": {"near": float(model.vis.map.znear * model.stat.extent),
                                  "far": float(model.vis.map.zfar * model.stat.extent)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-root", type=Path, default=Path("scenes/pickup_10_episode_arx_physics"))
    parser.add_argument("--output", type=Path, default=Path("docs/arx_camera_contract.json"))
    args = parser.parse_args()
    config = json.loads((args.scene_root / "scene/cameras.json").read_text())
    width, height = config["width"], config["height"]
    result = {"schema_version": "arx_scene_camera_contract_v1", "extraction_mujoco_version": mujoco.__version__,
        "source_required_mujoco_version": json.loads((args.scene_root / "runtime_config.json").read_text())["mujoco_version"],
        "primary_initial_state": "episode_000000",
        "conventions": {"world": "seed_blender_world_meters_z_up", "units": "meters, degrees for FOV",
            "transform": "column vectors: p_A = T_A_from_B @ p_B",
            "mujoco_camera_axes": "+X right, +Y up, -Z forward",
            "optical_camera_axes": "+X right, +Y down, +Z forward",
            "pixels": "top-left origin; K principal point (width/2,height/2), matching bench_env.camera_calibration",
            "projection": "p_optical = T_optical_from_world @ p_world; pixel_homogeneous = K @ p_optical[:3]",
            "scope": "Simulation geometry, not measured hardware calibration. Wrist world poses are state-dependent. No acone_base_link or gripper_base mapping is inferred."},
        "observation_fps": config["fps"],
        "scene_default": extract(args.scene_root / "scene/scene.xml", width, height, False),
        "episodes": {p.stem: extract(p, width, height, True) for p in sorted((args.scene_root / "episodes").glob("episode_*.xml"))}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {args.output}: {len(result['episodes'])} initial episode states plus scene default")


if __name__ == "__main__":
    main()
