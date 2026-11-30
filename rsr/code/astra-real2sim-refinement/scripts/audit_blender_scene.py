"""Run inside Blender against an independently computed PyBullet FK cache."""

import json
import sys
from pathlib import Path

import bpy
import numpy as np


def check(condition, message):
    if not condition:
        raise ValueError(message)


def triangle_signature(mesh):
    mesh.calc_loop_triangles()
    vertices = np.array([vertex.co[:] for vertex in mesh.vertices])
    triangles = np.array([triangle.vertices[:] for triangle in mesh.loop_triangles])
    points = np.rint(vertices[triangles] * 1e6).astype(np.int64)
    records = []
    for triangle in points:
        records.append(tuple(sorted(tuple(point) for point in triangle)))
    return sorted(records)


def main():
    args = sys.argv[sys.argv.index("--") + 1:]
    bindings = json.loads(Path(args[0]).read_text())
    expected = np.load(args[1])
    count = int(args[2])
    robot_assets = Path(args[3])
    scene = bpy.context.scene
    check(scene.frame_end - scene.frame_start + 1 == count, "Scene frame range mismatch")
    source_meshes = {}
    for link in ["base_link", *[f"link{i}" for i in range(1, 9)]]:
        before = set(bpy.data.objects)
        bpy.ops.wm.stl_import(filepath=str(robot_assets / "meshes" / (link + ".STL")))
        imported = list(set(bpy.data.objects) - before)
        check(len(imported) == 1, "Unexpected reference STL import")
        source_meshes[link] = triangle_signature(imported[0].data)
        bpy.data.objects.remove(imported[0], do_unlink=True)
    for arm in bindings["arms"]:
        check(set(arm["links"]) == set(source_meshes), "Incomplete original robot visuals")
        check(len(set(arm["links"].values())) == 9, "Repeated robot object binding")
        for link, object_name in arm["links"].items():
            obj = bpy.data.objects.get(object_name)
            check(obj is not None and obj.type == "MESH" and not obj.hide_render,
                  f"Missing or hidden robot mesh: {object_name}")
            check(not any(m.show_render for m in obj.modifiers), f"Geometry modifier on {object_name}")
            check(triangle_signature(obj.data) == source_meshes[link], f"Original STL mismatch: {object_name}")
    check(set(bindings["cameras"]) == {"front", "left", "right"}, "Three cameras required")
    cameras = {view: bpy.data.objects[name] for view, name in bindings["cameras"].items()}
    check(all(camera.type == "CAMERA" for camera in cameras.values()), "Invalid camera binding")
    first_mounts = {}
    max_fk_error = 0.0
    max_mount_error = 0.0
    for frame in range(count):
        scene.frame_set(scene.frame_start + frame)
        bpy.context.view_layer.update()
        for arm in bindings["arms"]:
            links = arm["links"]
            base_inverse = np.linalg.inv(np.array(bpy.data.objects[links["base_link"]].matrix_world))
            check(np.allclose(np.linalg.det(base_inverse[:3, :3]), 1, atol=1e-4), "Robot base scaled or mirrored")
            if arm["name"] in expected:
                for j in range(1, 7):
                    actual = base_inverse @ np.array(bpy.data.objects[links[f"link{j}"]].matrix_world)
                    error = float(np.max(np.abs(actual - expected[arm["name"]][frame, j - 1])))
                    max_fk_error = max(error, max_fk_error)
                    check(error < 2e-4, f"Measured URDF FK mismatch: {arm['name']} link{j}, frame {frame}: {error}")
            wrist = np.array(bpy.data.objects[links["link6"]].matrix_world)
            relative_camera = np.linalg.inv(wrist) @ np.array(cameras[arm["name"]].matrix_world)
            if frame == 0:
                first_mounts[arm["name"]] = relative_camera
            error = float(np.max(np.abs(first_mounts[arm["name"]] - relative_camera)))
            max_mount_error = max(error, max_mount_error)
            check(error < 2e-4, f"Wrist camera mount changed: {arm['name']}, frame {frame}")
        front = np.array(cameras["front"].matrix_world)
        if frame == 0:
            first_mounts["front"] = front
        check(np.max(np.abs(front - first_mounts["front"])) < 2e-4, "Front camera moved")
    report = {"frames": count, "original_meshes_match": True, "max_fk_matrix_error": max_fk_error,
              "max_wrist_mount_matrix_error": max_mount_error,
              "limitations": "Does not verify gripper travel calibration, pixel alignment, or task-specific physics."}
    Path(args[0]).with_name("independent_scene_validation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


main()
