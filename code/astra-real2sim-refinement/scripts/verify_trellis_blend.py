"""Check a previously saved Blender mesh and its packed textures."""
import bpy

meshes = [obj for obj in bpy.data.objects if obj.type == "MESH"]
images = [image for image in bpy.data.images if image.type == "IMAGE"]
assert meshes and sum(len(obj.data.polygons) for obj in meshes) > 0
assert images and all(image.packed_file for image in images)
print(f"Verified {bpy.data.filepath}: {len(meshes)} mesh objects, {len(images)} packed images")
