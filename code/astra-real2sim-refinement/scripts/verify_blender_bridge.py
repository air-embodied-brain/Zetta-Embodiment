"""Inspect the saved Blender artifact against solver cameras and replacement mesh."""
import argparse,json,sys,math,struct
from pathlib import Path
import bpy,numpy as np
from mathutils import Matrix,Quaternion,Vector

p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--manifest',type=Path)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);state=json.loads((a.run/'state.json').read_text())
if a.manifest:
    artifact=json.loads(a.manifest.read_text());state['accepted_revision']=artifact['revision'];state['accepted_evaluation']=str(Path(artifact['physical_state_source']).parent.parent)
scene=json.loads((a.run/'revisions'/state['accepted_revision']/'scene.json').read_text())
assert bpy.context.scene['real2sim_revision_file']==str((a.run/'revisions'/state['accepted_revision']/'scene.json').resolve()),'Saved Blender revision does not match requested audit'
z=np.load(Path(state['accepted_evaluation'])/'episode_000000/rollout.npz');checks=[]
for i,name in enumerate(z['camera_names']):
    camera=bpy.data.objects[str(name)];world=np.array(camera.matrix_world)
    pe=float(np.max(np.abs(world[:3,3]-z['camera_position'][0,i])))
    re=float(np.max(np.abs(world[:3,:3]-z['camera_rotation'][0,i])))
    fe=abs(math.degrees(camera.data.angle_y)-float(z['camera_fovy'][i]))
    assert pe<1e-6 and re<1e-6 and fe<1e-4,(name,pe,re,fe)
    checks.append({'camera':str(name),'position_error_m':pe,'rotation_error':re,'fovy_error_degrees':fe})
rack=next(x for x in scene['links'] if x['id']=='yellow_test_tube_rack')
part=next(x for x in rack['texture']['parts'] if x['mesh']=='rack_single_row_perforated_plate')
mesh_check=None
if part['mesh'] in rack['geo']['mesh_overrides']:
    ob=bpy.data.objects[part['blender_object']];bid=list(z['link_ids']).index(rack['id'])
    expected=Matrix.Translation(Vector(z['position'][0,bid]))@Quaternion(z['quaternion'][0,bid]).to_matrix().to_4x4()@Matrix.Diagonal(Vector([*rack['geo']['scale'],1]))
    err=float(np.max(np.abs(np.array(ob.matrix_world)-np.array(expected))))
    zz=[v.co.z for v in ob.data.vertices];thickness=max(zz)-min(zz)
    raw=Path(rack['geo']['mesh_overrides'][part['mesh']]['path']).read_bytes();n=struct.unpack_from('<I',raw,80)[0]
    dtype=np.dtype([('normal','<f4',(3,)),('vertices','<f4',(3,3)),('attribute','<u2')])
    triangles=np.frombuffer(raw,offset=84,count=n,dtype=dtype)['vertices'];expected_thickness=float(np.ptp(triangles[:,:,2]))
    assert err<1e-6 and abs(thickness-expected_thickness)<1e-6,(err,thickness,expected_thickness)
    mesh_check={'blender_object':ob.name,'plate_thickness_m':thickness,'body_transform_error':err}
material_checks=[]
def linear(value):return value/12.92 if value<=.04045 else ((value+.055)/1.055)**2.4
for link in scene['links']:
    for part in link['texture']['parts']:
        name=part['blender_object']
        ob=bpy.data.objects[name];assert len(ob.data.materials)==1,name
        mat=ob.data.materials[0];nodes=mat.node_tree.nodes
        node=next(n for n in nodes if n.type=='BSDF_PRINCIPLED')
        output=next(n for n in nodes if n.type=='OUTPUT_MATERIAL')
        assert output.inputs['Surface'].is_linked and output.inputs['Surface'].links[0].from_node==node,name
        expected=[linear(v) for v in part['rgba'][:3]]+[part['rgba'][3]]
        errors=[max(abs(a-b) for a,b in zip(node.inputs['Base Color'].default_value,expected)),
                abs(node.inputs['Alpha'].default_value-part['rgba'][3]),
                abs(node.inputs['Roughness'].default_value-part['roughness']),
                abs(node.inputs['Metallic'].default_value-part['metallic']),
                abs(node.inputs['Transmission Weight'].default_value)]
        assert max(errors)<1e-6,(name,errors)
        material_checks.append({'object':name,'alpha':part['rgba'][3],'max_parameter_error':max(errors)})
light_checks=[]
for name,prefix,power in [('refinement_key','key',350),('refinement_headlight','headlight',25)]:
    light=bpy.data.objects[name].data;d=scene['lighting']
    expected_d=max(d[prefix+'_diffuse_rgb']);expected_s=max(d[prefix+'_specular_rgb'])
    observed_d=light.energy*light.diffuse_factor/power;observed_s=light.energy*light.specular_factor/power
    assert abs(observed_d-expected_d)<1e-6 and abs(observed_s-expected_s)<1e-6
    light_checks.append({'light':name,'diffuse_weight':observed_d,'specular_weight':observed_s})
report={'revision':state['accepted_revision'],'cameras':checks,'replacement_geometry':mesh_check,'passed':True,'checked_frame':0,'materials':material_checks,'lights':light_checks,'radiometric_equivalence_claimed':False}
a.output.write_text(json.dumps(report,indent=2)+'\n');print('BLENDER_BRIDGE_VERIFIED',json.dumps(report))
