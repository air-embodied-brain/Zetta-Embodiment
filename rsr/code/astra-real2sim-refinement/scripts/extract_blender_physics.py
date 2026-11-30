"""Export hierarchy and hidden compound geometry for MuJoCo physics assembly."""

import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_blender_mujoco import save_obj


def serial(value):
    if hasattr(value, "to_list"):
        return value.to_list()
    if isinstance(value, (str, bool, int, float)):
        return value
    return str(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    output = Path(args.output)
    (output / "collision_assets").mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=args.source, use_scripts=False)
    scene = bpy.context.scene
    scene.frame_set(scene.frame_start)
    # Enable hidden inspection collections only for evaluating their collision meshes.
    for collection in bpy.data.collections:
        collection.hide_viewport = False
    objects = sorted(scene.objects, key=lambda item: item.name)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    records = []
    for index, obj in enumerate(objects):
        evaluated = obj.evaluated_get(depsgraph)
        position, rotation, scale = evaluated.matrix_world.decompose()
        record = {"name": obj.name, "type": obj.type, "parent": obj.parent.name if obj.parent else None,
            "properties": {key: serial(value) for key, value in obj.items()},
            "position": list(position), "quaternion": list(rotation), "scale": list(scale),
            "dimensions": list(obj.dimensions), "hide_render": obj.hide_render,
            "bounds": [list(corner) for corner in obj.bound_box],
            "rigid_body": None, "collision_asset": None}
        if obj.rigid_body:
            rigid = obj.rigid_body
            record["rigid_body"] = {key: getattr(rigid, key) for key in ("type", "mass", "friction", "restitution", "kinematic", "collision_shape", "collision_margin")}
        if obj.type == "MESH" and "collision" in obj.name.lower() and len(obj.data.vertices) >= 4:
            mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
            mesh.calc_loop_triangles()
            if len(mesh.vertices) >= 4 and len(mesh.loop_triangles):
                filename = f"collision_{index:04d}.obj"
                save_obj(output / "collision_assets" / filename, mesh, list(mesh.loop_triangles), scale)
                record["collision_asset"] = filename
            evaluated.to_mesh_clear()
        records.append(record)
    poses = np.empty((scene.frame_end - scene.frame_start + 1, len(objects), 7), dtype=np.float64)
    for frame in range(scene.frame_start, scene.frame_end + 1):
        scene.frame_set(frame)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        for index, obj in enumerate(objects):
            position, rotation, _ = obj.evaluated_get(depsgraph).matrix_world.decompose()
            poses[frame - scene.frame_start, index] = list(position) + list(rotation)
    np.savez_compressed(output / "source_poses.npz", poses=poses, names=np.array([obj.name for obj in objects]))
    (output / "physics_source.json").write_text(json.dumps({"source": args.source, "objects": records}, indent=2))
    print("PHYSICS_SOURCE_EXPORTED", len(records), "objects", sum(bool(r["collision_asset"]) for r in records), "colliders", flush=True)


if __name__ == "__main__":
    main()
