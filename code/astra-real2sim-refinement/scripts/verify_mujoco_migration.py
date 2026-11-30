"""Check portable assets, compiled geometry, and every exported video frame."""

import argparse
import hashlib
import json
from pathlib import Path

import av
import cv2
import mujoco
import numpy as np
import trimesh
from scipy.spatial import cKDTree


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(directory):
    export = json.loads((directory / "export_report.json").read_text())
    migration = json.loads((directory / "migration_report.json").read_text())
    model = mujoco.MjModel.from_xml_path(str(directory / "model.xml"))
    binary = mujoco.MjModel.from_binary_path(str(directory / "model.mjb"))
    if (model.nbody, model.ngeom, model.nmesh) != (binary.nbody, binary.ngeom, binary.nmesh):
        raise ValueError("Compiled binary does not match XML structure")
    geom_checks = []
    for obj in export["objects"]:
        for part in obj["parts"]:
            geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, part["geom"])
            mesh_id = model.geom_dataid[geom_id]
            start = model.mesh_vertadr[mesh_id]
            size = model.mesh_vertnum[mesh_id]
            matrix = np.zeros(9)
            mujoco.mju_quat2Mat(matrix, model.geom_quat[geom_id])
            restored = model.mesh_vert[start:start + size] @ matrix.reshape(3, 3).T + model.geom_pos[geom_id]
            original = trimesh.load(directory / "assets" / (part["geom"] + ".obj"), force="mesh", process=False)
            # Check both directions so missing geometry cannot pass one-sided distance.
            forward = cKDTree(restored).query(original.vertices)[0]
            backward = cKDTree(original.vertices).query(restored)[0]
            maximum = max(float(forward.max()), float(backward.max()))
            faces_match = int(model.mesh_facenum[mesh_id]) == part["triangles"]
            if maximum > 2e-5 or not faces_match:
                raise ValueError(f"Geometry changed during compilation: {part['geom']}: {maximum}, triangles={faces_match}")
            geom_checks.append({"mesh": part["geom"], "maximum_vertex_error_m": maximum, "triangles": part["triangles"]})
    video_checks = {}
    videos = [(directory / "videos" / (view + ".mp4"), export["width"], export["height"], view) for view in ("front", "left", "right")]
    videos.append((directory / "comparison_9_views.mp4", export["width"] * 3, export["height"] * 3 + 112, None))
    for path, width, height, view in videos:
        count, max_time_error, min_std, max_reference_mae = 0, 0.0, float("inf"), 0.0
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            for index, frame in enumerate(container.decode(stream)):
                if (frame.width, frame.height) != (width, height) or frame.pts is None:
                    raise ValueError("Invalid video dimensions or timestamps: " + str(path))
                error = abs(float(frame.pts * frame.time_base) - index / export["fps"])
                max_time_error = max(max_time_error, error)
                rgb = frame.to_ndarray(format="rgb24")
                min_std = min(min_std, float(rgb.std()))
                reference_path = directory / "evidence" / f"{view}_{index:06d}.png" if view else None
                if reference_path and reference_path.exists():
                    reference = cv2.cvtColor(cv2.imread(str(reference_path)), cv2.COLOR_BGR2RGB)
                    max_reference_mae = max(max_reference_mae, float(np.abs(rgb.astype(float) - reference).mean()))
                count += 1
        if count != export["frames"] or max_time_error > 1e-5 or min_std < 5 or max_reference_mae > 5:
            raise ValueError(f"Video verification failed: {path.name}: {count}, {max_time_error}, {min_std}, {max_reference_mae}")
        video_checks[path.relative_to(directory).as_posix()] = {"frames": count, "width": width, "height": height,
             "maximum_timestamp_error_s": max_time_error, "minimum_rgb_std": min_std,
             "maximum_sample_render_encoding_mae": max_reference_mae, "sha256": digest(path)}
    result = {"task": export["task"], "migration_checks_passed": True,
              "independent_mujoco_physics": False, "original_task_acceptance_changed": False,
              "maximum_mesh_vertex_error_m": max(r["maximum_vertex_error_m"] for r in geom_checks),
              "compiled_mesh_checks": geom_checks, "videos": video_checks,
              "all_frame_pose_error": migration["max_pose_error"],
              "xml_sha256": digest(directory / "model.xml"), "mjb_sha256": digest(directory / "model.mjb"),
              "replay_sha256": digest(directory / "replay.npz")}
    (directory / "verification.json").write_text(json.dumps(result, indent=2))
    print("VERIFIED", export["task"], len(geom_checks), "meshes", export["frames"], "frames x 4 videos", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task_dirs", nargs="+")
    args = parser.parse_args()
    for directory in args.task_dirs:
        verify(Path(directory))
