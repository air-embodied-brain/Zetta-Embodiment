"""Render a generated GLB with Blender: blender -b --python this.py -- mesh.glb preview.png."""
import sys
from pathlib import Path

import bpy
from mathutils import Vector

source, destination = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
bpy.ops.import_scene.gltf(filepath=str(Path(source).resolve()))
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 32
scene.render.resolution_x = 768
scene.render.resolution_y = 768
scene.render.resolution_percentage = 100
scene.world.color = (0.35, 0.35, 0.35)
points = [obj.matrix_world @ Vector(p) for obj in scene.objects if obj.type == "MESH" for p in obj.bound_box]
center = sum(points, Vector()) / len(points)
bpy.ops.object.camera_add(location=center + Vector((1.5, -2.5, 1.3)))
camera = bpy.context.object
camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
camera.data.type = "ORTHO"
camera.data.ortho_scale = 1.6
scene.camera = camera
for offset, energy, size in [((2, -3, 4), 450, 4), ((-3, -1, 2), 250, 3)]:
    bpy.ops.object.light_add(type="AREA", location=center + Vector(offset))
    light = bpy.context.object
    light.data.energy = energy
    light.data.shape = "DISK"
    light.data.size = size
    light.rotation_euler = (center - light.location).to_track_quat("-Z", "Y").to_euler()
scene.render.filepath = str(Path(destination).resolve())
bpy.ops.render.render(write_still=True)
