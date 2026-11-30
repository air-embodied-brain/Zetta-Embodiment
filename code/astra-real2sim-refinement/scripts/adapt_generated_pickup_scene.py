"""Normalize a generated pickup Blender scene for the repository rigid adapter."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


TUBES = {
    "Pink tube - physics cache playback": "pink_labelled_target_tube",
    "Other glass tube": "green_labelled_tube",
    "Other glass tube.001": "other_test_tube_0",
    "Other glass tube.002": "other_test_tube_1",
    "Other glass tube.003": "other_test_tube_2",
}


def parent_keep_world(child, parent):
    world = child.matrix_world.copy()
    child.parent = parent
    child.matrix_world = world


def cube(name, parent, location, dimensions, rotation_z=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1)
    obj = bpy.context.object
    obj.name = name
    obj.parent = parent
    obj.matrix_parent_inverse.identity()
    obj.location = location
    obj.rotation_euler = (0, 0, rotation_z)
    obj.dimensions = dimensions
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.hide_render = True
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parameters", type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    bpy.ops.wm.open_mainfile(filepath=str(args.source), use_scripts=False)
    scene = bpy.context.scene
    scene.frame_set(scene.frame_start)

    # The generated scene has five generic other tubes. The first carries the
    # green label. Keep a sixth unlabelled tube if present by selecting the last
    # remaining mesh with the same prefix.
    generic = sorted([o for o in scene.objects if o.name.startswith("Other glass tube")], key=lambda o: o.name)
    mapping = dict(TUBES)
    if len(generic) > 4:
        mapping[generic[4].name] = "other_test_tube_3"
    elif len(generic) == 4:
        # The generated reconstruction contains four generic tubes plus the
        # pink target. Add the sixth from the same editable source geometry.
        source = generic[-1]
        copy = source.copy(); copy.data = source.data.copy(); scene.collection.objects.link(copy)
        copy.name = "Other glass tube.004"
        copy.location.x += 0.026
        mapping[copy.name] = "other_test_tube_3"

    radius = 0.009
    height = 0.13764377748803017
    wall = 0.0012
    mass = 0.018
    body_parameters = []
    for source_name, key in mapping.items():
        if source_name not in scene.objects:
            continue
        root = scene.objects[source_name]
        root.name = "BODY " + key
        root["pickup_key"] = key
        root["mass_kg"] = mass
        root["friction"] = 2.0
        root["estimated_prior"] = True
        # Convex compound: closed base plus 24 thin wall boxes. This preserves
        # the hollow mouth unlike a single convex cylinder mesh.
        for segment in range(24):
            angle = segment * math.tau / 24
            local = (radius - wall / 2) * math.cos(angle), (radius - wall / 2) * math.sin(angle), 0
            cube(f"collision {key} wall {segment:02d}", root, local,
                 (wall, 2 * radius * math.tan(math.pi / 24), height), angle)
        cube(f"collision {key} base", root, (0, 0, -height / 2 + wall / 2),
             (radius * 1.7, radius * 1.7, wall))
        ixy = mass * (3 * radius * radius + height * height) / 12
        iz = mass * radius * radius / 2
        body_parameters.append({"key": key, "mass_kg": mass, "friction": 2.0,
                                "center_of_mass_m": [0, 0, 0],
                                "inertia_kg_m2": [[ixy, 0, 0], [0, ixy, 0], [0, 0, iz]],
                                "prior": "Episode-0 generated contact model; estimated, not measured"})

    for index in range(9):
        old = f"X5A_right_{'base_link' if index == 0 else f'link{index}'}"
        if old in scene.objects:
            scene.objects[old].name = "Measured right arm " + ("base_link" if index == 0 else f"link{index}")
    if "right" in scene.objects and "Measured right arm link6" in scene.objects:
        parent_keep_world(scene.objects["right"], scene.objects["Measured right arm link6"])
    pads = sorted([o for o in scene.objects if o.name.startswith("Right friction pad")], key=lambda o: o.name)
    for pad, link in zip(pads, ("link7", "link8")):
        pad.name = f"Measured right arm {link} jaw collision"
        parent_keep_world(pad, scene.objects[f"Measured right arm {link}"])
    # Existing adapter enables fixed collisions by semantic furniture names.
    for obj in scene.objects:
        if obj.name.startswith("rack_"):
            obj.name = "table fixed rack " + obj.name

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.parameters.write_text(json.dumps(body_parameters, indent=2) + "\n")
    bpy.ops.wm.save_as_mainfile(filepath=str(args.output))
    print("ADAPTED_PICKUP_SCENE", len(body_parameters), "free props", flush=True)


if __name__ == "__main__":
    main()
