"""Import one generated GLB into a self-contained Blender file."""
import sys
from pathlib import Path

import bpy


source, destination = (Path(value).resolve() for value in sys.argv[sys.argv.index("--") + 1:])
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
bpy.ops.import_scene.gltf(filepath=str(source))
meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
assert meshes, f"No mesh imported from {source}"
for image in bpy.data.images:
    if image.type == "IMAGE" and image.has_data and not image.packed_file:
        image.pack()
assert [image for image in bpy.data.images if image.type == "IMAGE"]
assert all(image.packed_file for image in bpy.data.images if image.type == "IMAGE")
bpy.ops.wm.save_as_mainfile(filepath=str(destination))
print(f"Saved {destination}: {len(meshes)} mesh objects, "
      f"{len([image for image in bpy.data.images if image.type == 'IMAGE'])} packed images")
