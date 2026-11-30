"""Export evaluated Blender geometry and animation to a MuJoCo mocap replay."""

import argparse
import hashlib
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix


def numbers(values):
    return " ".join(format(float(value), ".10g") for value in values)


def material_record(material):
    color = list(material.diffuse_color) if material else [0.6, 0.6, 0.6, 1.0]
    roughness = material.roughness if material else 0.5
    metallic = material.metallic if material else 0.0
    transmission = 0.0
    linked = []
    alpha_approximation = None
    if material and material.use_nodes:
        nodes = [node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED"]
        if nodes:
            node = nodes[0]
            color = list(node.inputs["Base Color"].default_value)
            color[3] = float(node.inputs["Alpha"].default_value)
            roughness = float(node.inputs["Roughness"].default_value)
            metallic = float(node.inputs["Metallic"].default_value)
            transmission = float(node.inputs["Transmission Weight"].default_value)
            linked = [socket.name for socket in node.inputs if socket.is_linked]
            if node.inputs["Alpha"].is_linked:
                alpha_node = node.inputs["Alpha"].links[0].from_node
                if alpha_node.type == "MAP_RANGE" and not any(alpha_node.inputs[name].is_linked for name in ("To Min", "To Max")):
                    bounds = [float(alpha_node.inputs[name].default_value) for name in ("To Min", "To Max")]
                    color[3] = max(0.0, min(1.0, sum(bounds) / 2))
                    alpha_approximation = {"method": "constant midpoint of source Map Range; view-dependent Fresnel is not supported", "source_range": bounds}
    # MuJoCo has alpha blending, but no Blender transmission/refraction shader.
    if transmission > 0:
        color[3] *= max(0.18, 1.0 - 0.75 * transmission)
    linear = color[:]
    # MuJoCo does not apply Blender's color-management stage.
    color[:3] = [12.92 * max(0, value) if value <= 0.0031308 else 1.055 * value ** (1 / 2.4) - 0.055 for value in color[:3]]
    return {"name": material.name if material else "default", "rgba": color, "rgba_linear": linear,
            "roughness": roughness, "metallic": metallic, "transmission": transmission,
            "linked_inputs_approximated": linked, "alpha_approximation": alpha_approximation}


def save_obj(path, mesh, triangles, scale):
    vertices = np.array([vertex.co[:] for vertex in mesh.vertices], dtype=np.float64)
    vertices *= np.asarray(scale)
    used = sorted({int(index) for tri in triangles for index in tri.vertices})
    index_map = {value: index + 1 for index, value in enumerate(used)}
    if len(used) < 4:
        raise ValueError(f"Mesh has fewer than four vertices: {path.name}")
    normal_matrix = Matrix.Diagonal(scale).inverted_safe().transposed()
    reverse = float(np.prod(scale)) < 0
    lines = ["# Evaluated Blender mesh, scale baked; no geometry decimation."]
    lines.extend("v " + numbers(vertices[index]) for index in used)
    normals = []
    for tri in triangles:
        for loop_index in tri.loops:
            normal = normal_matrix @ mesh.corner_normals[loop_index].vector
            normal.normalize()
            normals.append(normal)
    lines.extend("vn " + numbers(normal) for normal in normals)
    for index, tri in enumerate(triangles):
        corners = list(range(3))
        if reverse:
            corners.reverse()
        lines.append("f " + " ".join(f"{index_map[int(tri.vertices[corner])]}//{3 * index + corner + 1}" for corner in corners))
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return {"vertices": len(used), "triangles": len(triangles)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--task", required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    source, output = Path(args.source), Path(args.output)
    (output / "assets").mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(source), use_scripts=False)
    scene = bpy.context.scene
    scene.frame_set(scene.frame_start)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    width = round(scene.render.resolution_x * scene.render.resolution_percentage / 100)
    height = round(scene.render.resolution_y * scene.render.resolution_percentage / 100)
    fps = scene.render.fps / scene.render.fps_base
    cameras = []
    for view in ("front", "left", "right"):
        candidates = [obj for obj in scene.objects if obj.type == "CAMERA" and view in obj.name.lower()]
        if len(candidates) != 1:
            raise ValueError(f"Ambiguous {view} camera: {[obj.name for obj in candidates]}")
        cameras.append((view, candidates[0]))
    objects = []
    skipped = []
    for obj in sorted(scene.objects, key=lambda item: item.name):
        if obj.type not in {"MESH", "CURVE", "FONT", "SURFACE", "META"}:
            continue
        per_view = args.task == "PlaceBeaker" and obj.name.startswith("Right wrist stationary")
        hidden_collection = bool(obj.users_collection) and all(c.hide_render for c in obj.users_collection)
        if (obj.hide_render or hidden_collection) and not per_view:
            skipped.append(obj.name)
            continue
        objects.append(obj)
    xml = ET.Element("mujoco", model=args.task + "_blender_replay")
    ET.SubElement(xml, "compiler", angle="radian", meshdir="assets", inertiafromgeom="false", fusestatic="false")
    ET.SubElement(xml, "option", timestep="0.002", gravity="0 0 -9.81")
    visual = ET.SubElement(xml, "visual")
    ET.SubElement(visual, "global", offwidth=str(width), offheight=str(height))
    ET.SubElement(visual, "quality", shadowsize="2048", offsamples="4")
    ET.SubElement(visual, "headlight", ambient="0.35 0.35 0.35", diffuse="0.6 0.6 0.6", specular="0.2 0.2 0.2")
    ET.SubElement(visual, "map", znear="0.0001", zfar="50")
    ET.SubElement(xml, "statistic", extent="2", center="0.3 0.2 0.2")
    asset = ET.SubElement(xml, "asset")
    default = ET.SubElement(xml, "default")
    ET.SubElement(default, "geom", contype="0", conaffinity="0", group="0")
    world = ET.SubElement(xml, "worldbody")
    ET.SubElement(world, "light", name="key", pos="0.5 -0.5 1.8", dir="-0.1 0.3 -1", directional="true", diffuse="0.6 0.6 0.6", castshadow="false")
    ET.SubElement(world, "light", name="fill", pos="-0.5 0.5 1", dir="0.5 -0.2 -1", directional="true", diffuse="0.3 0.3 0.3", castshadow="false")
    records, scales = [], []
    for object_index, obj in enumerate(objects):
        evaluated = obj.evaluated_get(depsgraph)
        position, quaternion, scale = evaluated.matrix_world.decompose()
        if min(abs(value) for value in scale) < 1e-12:
            raise ValueError("Zero initial scale: " + obj.name)
        scales.append(list(scale))
        body_name = f"object_{object_index:04d}"
        body = ET.SubElement(world, "body", name=body_name, mocap="true", pos=numbers(position), quat=numbers(quaternion))
        ET.SubElement(body, "inertial", pos="0 0 0", mass="1", diaginertia="1 1 1")
        mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
        mesh.calc_loop_triangles()
        groups = {}
        for tri in mesh.loop_triangles:
            groups.setdefault(tri.material_index, []).append(tri)
        record = {"name": obj.name, "body": body_name, "scale_baked": list(scale), "parts": [],
                  "visible_views": ["right"] if args.task == "PlaceBeaker" and obj.name.startswith("Right wrist stationary") else ["front", "left", "right"],
                  "modifiers_evaluated": [modifier.type for modifier in obj.modifiers]}
        for material_index, triangles in groups.items():
            mesh_name = f"mesh_{object_index:04d}_{material_index}"
            geometry = save_obj(output / "assets" / (mesh_name + ".obj"), mesh, triangles, scale)
            material = mesh.materials[material_index] if len(mesh.materials) > material_index else None
            material_info = material_record(material)
            ET.SubElement(asset, "mesh", name=mesh_name, file=mesh_name + ".obj", inertia="shell")
            ET.SubElement(asset, "material", name=mesh_name + "_material", rgba=numbers(material_info["rgba"]),
                          specular=str(0.2 + 0.5 * material_info["metallic"]),
                          shininess=str(max(0.02, 1.0 - material_info["roughness"])), reflectance="0")
            ET.SubElement(body, "geom", name=mesh_name, type="mesh", mesh=mesh_name, material=mesh_name + "_material")
            record["parts"].append({"geom": mesh_name, **geometry, "material": material_info})
        evaluated.to_mesh_clear()
        records.append(record)
    camera_records = []
    for view, camera in cameras:
        if camera.data.type != "PERSP":
            raise ValueError("Unsupported camera type: " + camera.data.type)
        projection = np.array(camera.calc_matrix_camera(depsgraph, x=width, y=height,
                    scale_x=scene.render.pixel_aspect_x, scale_y=scene.render.pixel_aspect_y))
        fovy = math.degrees(2 * math.atan(1 / projection[1, 1]))
        pos, quat, _ = camera.matrix_world.decompose()
        body = ET.SubElement(world, "body", name="camera_body_" + view, mocap="true", pos=numbers(pos), quat=numbers(quat))
        ET.SubElement(body, "inertial", pos="0 0 0", mass="1", diaginertia="1 1 1")
        ET.SubElement(body, "camera", name=view, ipd="0", resolution=f"{width} {height}", sensorsize=f"{width} {height}",
                      focalpixel=numbers([projection[0, 0] * width / 2, projection[1, 1] * height / 2]),
                      principalpixel=numbers([projection[0, 2] * width / 2, projection[1, 2] * height / 2]))
        camera_records.append({"name": view, "source": camera.name, "body": "camera_body_" + view,
                               "fovy": fovy, "projection": projection.tolist()})
    count = scene.frame_end - scene.frame_start + 1
    all_objects = objects + [camera for _, camera in cameras]
    poses = np.empty((count, len(all_objects), 7), dtype=np.float64)
    max_matrix_error, max_scale_error = 0.0, 0.0
    for index, frame in enumerate(range(scene.frame_start, scene.frame_end + 1)):
        scene.frame_set(frame)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        for object_index, obj in enumerate(all_objects):
            matrix = obj.evaluated_get(depsgraph).matrix_world
            pos, quat, scale = matrix.decompose()
            poses[index, object_index] = list(pos) + list(quat)
            reconstructed = Matrix.LocRotScale(pos, quat, scale)
            max_matrix_error = max(max_matrix_error, float(np.max(np.abs(np.array(matrix) - np.array(reconstructed)))))
            if object_index < len(objects):
                max_scale_error = max(max_scale_error, float(np.max(np.abs(np.array(scale) - scales[object_index]))))
        if index % 250 == 0:
            print("EXPORTED_POSES", args.task, index, "/", count, flush=True)
    if not np.isfinite(poses).all() or max_matrix_error > 2e-5 or max_scale_error > 2e-5:
        raise ValueError(f"Unsupported transform: shear={max_matrix_error}, changing_scale={max_scale_error}")
    np.savez_compressed(output / "replay.npz", poses=poses,
                        body_names=np.array([r["body"] for r in records + camera_records]),
                        timestamps=np.arange(count) / fps)
    ET.indent(xml)
    ET.ElementTree(xml).write(output / "model.xml", encoding="utf-8", xml_declaration=True)
    report = {"task": args.task, "mode": "kinematic_replay", "independent_mujoco_physics": False,
              "source_scene": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "frames": count, "fps": fps, "width": width, "height": height,
              "blender_frame_start": scene.frame_start, "objects": records, "cameras": camera_records,
              "hidden_objects_excluded": skipped, "max_matrix_decomposition_error": max_matrix_error,
              "max_scale_change": max_scale_error,
              "limitations": ["Mocap playback of Blender's saved animation; no new contact solve or task acceptance.",
                 "Visual geometry is preserved without decimation. Collision geometry is disabled.",
                 "Blender shaders, refraction, color management and lighting are approximated.",
                 "Dummy mocap inertials have no physical interpretation; model is a visual replay model."]}
    (output / "export_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("EXPORT_COMPLETE", args.task, count, len(objects), flush=True)


if __name__ == "__main__":
    main()
