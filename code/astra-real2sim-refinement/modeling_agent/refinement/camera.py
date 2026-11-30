"""Shared camera parameters attached to immutable source link identities."""
from pathlib import Path
import copy,xml.etree.ElementTree as ET
import numpy as np

FIELDS={'position','quaternion_wxyz','fovy','parent_link'}

def source_camera(scene,name):
    root=ET.parse(Path(scene['seed_dir'])/'scene.xml').getroot()
    parents={c:p for p in root.iter() for c in p}
    node=root.find(".//camera[@name='"+name+"']")
    if node is None:raise ValueError('Unknown camera: '+name)
    parent=parents[node]
    return {'position':np.fromstring(node.get('pos','0 0 0'),sep=' ').tolist(),
            'quaternion_wxyz':np.fromstring(node.get('quat','1 0 0 0'),sep=' ').tolist(),
            'fovy':float(node.get('fovy','45')),'parent_link':parent.get('name') if parent.tag=='body' else None}

def validate_cameras(scene):
    cameras=scene.get('cameras',{})
    if not isinstance(cameras,dict):raise ValueError('Camera overrides must be a mapping')
    links={x['id'] for x in scene['links']}
    for name,spec in cameras.items():
        if not isinstance(name,str) or not name or set(spec)!=FIELDS:raise ValueError('Invalid camera fields')
        pos=np.asarray(spec['position'],float);q=np.asarray(spec['quaternion_wxyz'],float)
        if pos.shape!=(3,) or not np.isfinite(pos).all() or np.any(np.abs(pos)>10):raise ValueError('Invalid camera position')
        if q.shape!=(4,) or not np.isfinite(q).all() or not np.isclose(np.linalg.norm(q),1.,atol=1e-6,rtol=0):raise ValueError('Camera quaternion must be normalized')
        if not np.isfinite(spec['fovy']) or not 5<=spec['fovy']<=150:raise ValueError('Invalid camera fovy')
        if spec['parent_link'] is not None and spec['parent_link'] not in links:raise ValueError('Unknown camera parent')

def patch_camera(scene,name,changes):
    if not set(changes).issubset(FIELDS-{'parent_link'}):raise ValueError('Camera parent and unknown fields cannot be patched')
    current=scene.setdefault('cameras',{}).setdefault(name,source_camera(scene,name))
    current.update(copy.deepcopy(changes))

def compile_cameras(scene,root):
    parents={c:p for p in root.iter() for c in p}
    for name,spec in scene.get('cameras',{}).items():
        node=root.find(".//camera[@name='"+name+"']")
        if node is None:raise ValueError('Unknown camera: '+name)
        parent=parents[node];owner=parent.get('name') if parent.tag=='body' else None
        if owner!=spec['parent_link']:raise ValueError('Camera attachment changed')
        node.set('pos',' '.join(format(x,'.12g') for x in spec['position']))
        node.set('quat',' '.join(format(x,'.12g') for x in spec['quaternion_wxyz']))
        node.set('fovy',str(spec['fovy']))
