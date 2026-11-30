"""Explicit task-scoped collision topology replacements, independent of visual meshes."""
import copy,re
import numpy as np
import xml.etree.ElementTree as ET
KINDS={'box':3,'sphere':1,'cylinder':2,'capsule':2}

def validate_proxy(link):
 spec=link['geo'].get('collision_primitives')
 if spec is None:return
 if not isinstance(spec,dict) or set(spec)!={'parts','rationale'} or not spec['rationale'] or not isinstance(spec['parts'],list) or not 1<=len(spec['parts'])<=128:raise ValueError('Collision proxy needs 1-128 explicit parts and a rationale')
 if link['geo'].get('collision_overrides'):raise ValueError('Choose either mesh collision overrides or a primitive proxy')
 seen=set()
 for part in spec['parts']:
  if set(part)-{'id','type','size','position','quaternion_wxyz'} or not {'id','type','size','position'}<=set(part):raise ValueError('Invalid collision proxy fields')
  if not isinstance(part['id'],str) or not re.fullmatch('[a-zA-Z0-9_]+',part['id']) or part['id'] in seen:raise ValueError('Collision part IDs must be unique identifiers')
  seen.add(part['id']);kind=part['type']
  if kind not in KINDS:raise ValueError('Unsupported collision primitive')
  size=np.asarray(part['size'],float);pos=np.asarray(part['position'],float);q=np.asarray(part.get('quaternion_wxyz',[1,0,0,0]),float)
  if size.shape!=(KINDS[kind],) or not np.isfinite(size).all() or np.any(size<=0) or np.any(size>2):raise ValueError('Invalid collision primitive size')
  if pos.shape!=(3,) or not np.isfinite(pos).all() or max(abs(pos))>3:raise ValueError('Invalid collision primitive position')
  if q.shape!=(4,) or not np.isfinite(q).all() or not np.isclose(np.linalg.norm(q),1.,atol=1e-6):raise ValueError('Collision quaternion must be normalized')

def replace_collisions(link,body):
 spec=link['geo'].get('collision_primitives')
 if spec is None:return
 validate_proxy(link);previous=[g for g in body.findall('geom') if g.get('group')!='2']
 if not previous:raise ValueError('A proxy must replace an existing owned collision model')
 template=copy.deepcopy(previous[0].attrib)
 for key in ['name','type','size','pos','quat','euler','axisangle','xyaxes','zaxis','fromto','mesh','hfield','material','rgba','mass','density']:template.pop(key,None)
 for g in previous:body.remove(g)
 for part in spec['parts']:
  attrs={**template,'name':'cp_'+link['id']+'_'+part['id'],'type':part['type'],'group':'3','size':' '.join(map(str,part['size'])),'pos':' '.join(map(str,part['position'])),'quat':' '.join(map(str,part.get('quaternion_wxyz',[1,0,0,0]))),'rgba':'.1 .8 .2 .3'}
  ET.SubElement(body,'geom',attrs)
