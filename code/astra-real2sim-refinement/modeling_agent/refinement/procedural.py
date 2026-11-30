"""Additional shared rigid assets and first-frame-only episode initialization."""
import copy, re, math
from pathlib import Path
import numpy as np
import xml.etree.ElementTree as ET
from .data import sha_file

def text(values):return ' '.join(f'{float(v):.12g}' for v in values)

def validate_procedural(scene):
    for link in scene['links']:
        if 'procedural' not in link:continue
        if link['parent'] is not None:raise ValueError('Procedural assets must be world-root links')
        if not re.fullmatch('[a-z][a-z0-9_]*',link['id']):raise ValueError('Invalid procedural name')
        parts=link['procedural']['parts']
        if not parts:raise ValueError('Empty procedural asset')
        names=[]
        for p in parts:
            names.append(p['name'])
            if p['type'] not in ['box','cylinder','sphere','capsule','mesh']:raise ValueError('Unsupported primitive')
            if p['role'] not in ['visual','collision']:raise ValueError('Invalid part role')
            if len(p.get('position',[0,0,0]))!=3:raise ValueError('Invalid part position')
            if p['type']=='mesh':
                if sha_file(p['path'])!=p['sha256']:raise ValueError('Procedural mesh hash mismatch')
            else:
                size=np.asarray(p['size'],float)
                if not np.isfinite(size).all() or np.any(size<=0):raise ValueError('Invalid primitive size')
                if len(size)!={'box':3,'sphere':1,'cylinder':2,'capsule':2}[p['type']]:raise ValueError('Wrong primitive size')
        if len(names)!=len(set(names)):raise ValueError('Duplicate procedural parts')
        if link['dynamic'] and link['physics']['mass_kg'] is None:raise ValueError('Dynamic assets need mass')
    fit=scene.get("initialization_model",{})
    if set(fit)-{"upright_target","target_xy_offset","target_z_offset","root_offsets","support_groups"}:raise ValueError("Unknown initialization model field")
    if not isinstance(fit.get("upright_target",False),bool):raise ValueError("Upright flag must be boolean")
    xy=np.asarray(fit.get("target_xy_offset",[0,0]),float);z=fit.get("target_z_offset",0)
    if xy.shape!=(2,) or not np.isfinite(xy).all() or max(abs(xy))>.03 or not math.isfinite(z) or abs(z)>.01:raise ValueError("Invalid first-frame correction prior")
    roots=fit.get("root_offsets",{})
    if not isinstance(roots,dict):raise ValueError("Root offsets must be a mapping")
    lookup={link['id']:link for link in scene['links']}
    for name,offset in roots.items():
        if name not in lookup or lookup[name]['parent'] is not None:raise ValueError("Only root-link calibration is supported")
        if set(offset)-{'position','rotation_vector'}:raise ValueError("Unknown root calibration field")
        pos=np.asarray(offset.get('position',[0,0,0]),float);rot=np.asarray(offset.get('rotation_vector',[0,0,0]),float)
        if pos.shape!=(3,) or rot.shape!=(3,) or not np.isfinite(pos).all() or not np.isfinite(rot).all() or max(abs(pos))>.05 or np.linalg.norm(rot)>.3:raise ValueError("Root calibration outside prior bounds")
    groups=fit.get('support_groups',[]);members=[];supports=[]
    if not isinstance(groups,list):raise ValueError('Support groups must be a list')
    for group in groups:
        if set(group)!={'support','members','scale_axes'}:raise ValueError('Invalid support group fields')
        supports.append(group['support']);members.extend(group['members'])
        if not group['members'] or len(group['scale_axes'])!=3 or any(not isinstance(v,bool) for v in group['scale_axes']):raise ValueError('Invalid support members/axes')
        for name in [group['support'],*group['members']]:
            if name not in lookup or lookup[name]['parent'] is not None:raise ValueError('Support group requires known independent root links')
    if len(members)!=len(set(members)) or set(members)&set(supports):raise ValueError('Overlapping or nested reset support groups')
    init=scene.get('episode_initialization',{})
    for eid,entry in init.items():
        if not eid.isdigit() or entry.get('source_frames')!=[0] or not entry.get('evidence'):raise ValueError('Initialization requires first-frame evidence')
        for name,pose in entry['poses'].items():
            if name not in {l['id'] for l in scene['links']}:raise ValueError('Unknown initialized link')
            p=np.asarray(pose['position']);q=np.asarray(pose['quaternion_wxyz'])
            if p.shape!=(3,) or q.shape!=(4,) or not np.isfinite(p).all() or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1)>1e-5:raise ValueError('Invalid initial pose')
            if not isinstance(pose.get('present',True),bool):raise ValueError('Presence must be boolean')

def append_bodies(scene,root):
    asset=root.find('asset');world=root.find('worldbody')
    if any('procedural' in link for link in scene['links']):root.find('option').set('jacobian','dense')
    for link in scene['links']:
        if 'procedural' not in link:continue
        if any(b.get('name')==link['id'] for b in root.iter('body')):raise ValueError('Procedural name conflicts with seed')
        pose=link['rest_pose'];body=ET.SubElement(world,'body',name=link['id'],pos=text(pose['position']),quat=text(pose['quaternion_wxyz']))
        if link['dynamic']:
            ET.SubElement(body,'freejoint',name=link['id']+'_free')
            mass=link['physics']['mass_kg'];extent=np.asarray(link['procedural']['inertia_box_half_size'])
            inertia=mass/3*np.array([extent[1]**2+extent[2]**2,extent[0]**2+extent[2]**2,extent[0]**2+extent[1]**2])
            ET.SubElement(body,'inertial',mass=str(mass),pos=text(link['procedural'].get('center_of_mass',[0,0,0])),fullinertia=text([*inertia,0,0,0]))
        for p in link['procedural']['parts']:
            attrs={'name':p['name'],'type':p['type'],'pos':text(p.get('position',[0,0,0])),'group':'2' if p['role']=='visual' else '3'}
            if 'quaternion_wxyz' in p:attrs['quat']=text(p['quaternion_wxyz'])
            if p['type']=='mesh':
                ET.SubElement(asset,'mesh',name=p['name']+'_mesh',file=str(Path(p['path']).resolve()))
                attrs['mesh']=p['name']+'_mesh'
            else:attrs['size']=text(p['size'])
            if p['role']=='visual':
                mat=p['name']+'_material';ET.SubElement(asset,'material',name=mat,rgba='1 1 1 1');attrs.update(material=mat,contype='0',conaffinity='0',density='0')
            else:attrs.update(friction='0.6 0.0001 0.00001',rgba='0 0 0 0')
            ET.SubElement(body,'geom',**attrs)

def initialization(scene,episode_index,base):
    from .primitive_mesh import quaternion_matrix
    result=copy.deepcopy(base or {})
    if episode_index is not None:result.update(copy.deepcopy(scene.get('episode_initialization',{}).get(str(episode_index),{}).get('poses',{})))
    original=copy.deepcopy(result);fit=scene.get('initialization_model',{});lookup={link['id']:link for link in scene['links']}
    def product(a,b):
        return np.r_[a[0]*b[0]-np.dot(a[1:],b[1:]),a[0]*b[1:]+b[0]*a[1:]+np.cross(a[1:],b[1:])]
    def offset_pose(pose,offset):
        pose['position']=(np.asarray(pose['position'])+offset.get('position',[0,0,0])).tolist()
        vector=np.asarray(offset.get('rotation_vector',[0,0,0]),float);angle=np.linalg.norm(vector)
        dq=np.r_[np.cos(angle/2),vector*(np.sin(angle/2)/angle if angle>1e-12 else .5)]
        q=product(dq,np.asarray(pose['quaternion_wxyz'],float));pose['quaternion_wxyz']=(q/np.linalg.norm(q)).tolist()
        return pose
    for name,offset in fit.get('root_offsets',{}).items():offset_pose(result.setdefault(name,copy.deepcopy(lookup[name]['rest_pose'])),offset)
    for group in fit.get('support_groups',[]):
        name=group['support'];old=original.get(name,lookup[name]['rest_pose']);new=result.get(name,lookup[name]['rest_pose'])
        oldq=np.asarray(old['quaternion_wxyz']);newq=np.asarray(new['quaternion_wxyz']);delta=product(newq,oldq*np.array([1,-1,-1,-1]));Rold=quaternion_matrix(oldq);Rnew=quaternion_matrix(newq)
        scale=np.where(group['scale_axes'],lookup[name]['geo']['scale'],1.)
        for member in group['members']:
            pose=copy.deepcopy(original.get(member,lookup[member]['rest_pose']));local=Rold.T@(np.asarray(pose['position'])-old['position'])
            pose['position']=(np.asarray(new['position'])+Rnew@(local*scale)).tolist();q=product(delta,np.asarray(pose['quaternion_wxyz']));pose['quaternion_wxyz']=(q/np.linalg.norm(q)).tolist()
            result[member]=offset_pose(pose,fit.get('root_offsets',{}).get(member,{}))
    target=result.get('pink_labelled_target_tube')
    if target is not None:
        if fit.get('upright_target',False):target['quaternion_wxyz']=[1,0,0,0]
        target['position']=(np.asarray(target['position'])+[*fit.get('target_xy_offset',[0,0]),fit.get('target_z_offset',0)]).tolist()
    return result
