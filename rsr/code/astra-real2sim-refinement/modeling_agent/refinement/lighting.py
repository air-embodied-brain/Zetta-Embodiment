"""Shared lighting parameters; real observations are never photometrically edited."""
from pathlib import Path
import xml.etree.ElementTree as ET
import copy,numpy as np

DEFAULTS={'ambient_rgb':[.4,.4,.4],'headlight_diffuse_rgb':[.6,.6,.6],'headlight_specular_rgb':[.15,.15,.15],
          'key_diffuse_rgb':[.7,.7,.7],'key_specular_rgb':[.3,.3,.3],'key_position':[.4,.4,1.6],
          'key_direction':[0.,0.,-1.],'key_castshadow':True}

def source_lighting(scene):
    r=ET.parse(Path(scene['seed_dir'])/'scene.xml').getroot();result=copy.deepcopy(DEFAULTS)
    h=r.find('visual/headlight');key=r.find('worldbody/light')
    for name,attr in [('ambient_rgb','ambient'),('headlight_diffuse_rgb','diffuse'),('headlight_specular_rgb','specular')]:
        if h is not None and h.get(attr):result[name]=np.fromstring(h.get(attr),sep=' ').tolist()
    for name,attr in [('key_diffuse_rgb','diffuse'),('key_specular_rgb','specular'),('key_position','pos'),('key_direction','dir')]:
        if key is not None and key.get(attr):result[name]=np.fromstring(key.get(attr),sep=' ').tolist()
    if key is not None:result['key_castshadow']=key.get('castshadow','true')=='true'
    return result

def validate_lighting(scene):
    if 'lighting' not in scene:return
    value=scene['lighting']
    if set(value)!=set(DEFAULTS):raise ValueError('Invalid lighting fields')
    for name,item in value.items():
        if name=='key_castshadow':
            if not isinstance(item,bool):raise ValueError('Invalid shadow flag')
            continue
        x=np.asarray(item,float)
        if x.shape!=(3,) or not np.isfinite(x).all():raise ValueError('Invalid lighting vector')
        if name.endswith('_rgb') and (np.any(x<0) or np.any(x>3)):raise ValueError('Lighting RGB must be in [0,3]')
        if name=='key_position' and np.any(np.abs(x)>10):raise ValueError('Light position outside scene bounds')
        if name=='key_direction' and np.linalg.norm(x)<1e-8:raise ValueError('Light direction cannot be zero')

def patch_lighting(scene,changes):
    if not set(changes).issubset(DEFAULTS):raise ValueError('Unknown lighting parameter')
    current=scene.setdefault('lighting',source_lighting(scene));current.update(copy.deepcopy(changes))

def compile_lighting(scene,root):
    if 'lighting' not in scene:return
    x=scene['lighting'];visual=root.find('visual')
    if visual is None:visual=ET.SubElement(root,'visual')
    head=visual.find('headlight')
    if head is None:head=ET.SubElement(visual,'headlight')
    for name,attr in [('ambient_rgb','ambient'),('headlight_diffuse_rgb','diffuse'),('headlight_specular_rgb','specular')]:head.set(attr,' '.join(map(str,x[name])))
    key=root.find('worldbody/light')
    if key is None:key=ET.SubElement(root.find('worldbody'),'light')
    for name,attr in [('key_diffuse_rgb','diffuse'),('key_specular_rgb','specular'),('key_position','pos'),('key_direction','dir')]:key.set(attr,' '.join(map(str,x[name])))
    key.set('castshadow','true' if x['key_castshadow'] else 'false')
