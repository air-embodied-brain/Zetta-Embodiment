"""Blender bindings for procedural rigid assets and explicit lighting settings."""
import math
import bpy
from mathutils import Matrix,Vector,Quaternion

def linear(value):
    return value/12.92 if value<=.04045 else ((value+.055)/1.055)**2.4

def appearance_material(name,appearance):
    """Map the shared RGBA scalar model to Cycles, including shader opacity."""
    mat=bpy.data.materials.new(name+'_material');mat.use_nodes=True
    nodes=mat.node_tree.nodes;nodes.clear()
    node=nodes.new('ShaderNodeBsdfPrincipled');out=nodes.new('ShaderNodeOutputMaterial')
    mat.node_tree.links.new(node.outputs['BSDF'],out.inputs['Surface'])
    rgba=[linear(c) for c in appearance['rgba'][:3]]+[appearance['rgba'][3]]
    node.inputs['Base Color'].default_value=rgba
    node.inputs['Alpha'].default_value=rgba[3]
    node.inputs['Roughness'].default_value=appearance['roughness']
    node.inputs['Metallic'].default_value=appearance['metallic']
    node.inputs['Transmission Weight'].default_value=0
    mat.diffuse_color=rgba
    mat['real2sim_appearance_mapping']='sRGB base color to linear; RGBA alpha is opacity, not refractive transmission. No recovered texture maps.'
    return mat

def procedural_object(part,appearance):
    kind=part['type']
    if kind=='mesh':
        before=set(bpy.data.objects);bpy.ops.wm.stl_import(filepath=part['path'])
        ob=next(o for o in bpy.data.objects if o not in before)
    elif kind=='box':
        bpy.ops.mesh.primitive_cube_add(size=2);ob=bpy.context.object;ob.scale=part['size']
    elif kind in ['cylinder','capsule']:
        bpy.ops.mesh.primitive_cylinder_add(vertices=48,radius=part['size'][0],depth=2*part['size'][1]);ob=bpy.context.object
    else:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32,ring_count=16,radius=part['size'][0]);ob=bpy.context.object
    ob.name=part['name'];bpy.context.view_layer.objects.active=ob;bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    ob.data.materials.append(appearance_material(part['name'],appearance))
    local=Matrix.Translation(Vector(part.get('position',[0,0,0])))@Quaternion(part.get('quaternion_wxyz',[1,0,0,0])).to_matrix().to_4x4()
    return ob,local

def lighting(scene,spec,camera_names):
    if 'lighting' not in spec:return {}
    for ob in list(scene.objects):
        if ob.type=='LIGHT':bpy.data.objects.remove(ob,do_unlink=True)
    d=spec['lighting'];scene.world=scene.world.copy() if scene.world else bpy.data.worlds.new('refinement_world');scene.world.use_nodes=True
    bg=scene.world.node_tree.nodes.get('Background');ambient=d['ambient_rgb'];strength=max(ambient)
    bg.inputs['Color'].default_value=[v/max(strength,1e-9) for v in ambient]+[1];bg.inputs['Strength'].default_value=strength
    def make(name,diffuse,specular,power,kind):
        light=bpy.data.lights.new(name,kind)
        dmax=max(diffuse);smax=max(specular);scale=max(dmax,smax)
        tint=diffuse if dmax>0 else specular;tmax=max(tint)
        light.energy=power*scale;light.color=[v/max(tmax,1e-9) for v in tint]
        light.diffuse_factor=dmax/max(scale,1e-9)
        light.specular_factor=smax/max(scale,1e-9)
        ob=bpy.data.objects.new(name,light);scene.collection.objects.link(ob);return ob
    key=make('refinement_key',d['key_diffuse_rgb'],d['key_specular_rgb'],350,'SPOT')
    key.location=d['key_position'];key.rotation_euler=Vector(d['key_direction']).to_track_quat('-Z','Y').to_euler()
    key.data.spot_size=math.pi/2;key.data.spot_blend=.5;key.data.shadow_soft_size=.04;key.data.use_shadow=d['key_castshadow']
    head=make('refinement_headlight',d['headlight_diffuse_rgb'],d['headlight_specular_rgb'],25,'AREA');head.data.size=.15
    scene['lighting_mapping_note']='MuJoCo normalized light weights mapped to Cycles energies (key 350 W/unit, camera 25 W/unit); diffuse/specular strengths applied separately with a shared diffuse tint. Backend appearance requires separate calibration, not RGB-equivalent.'
    return {'head':head,'key':key}
