"""Convex primitive conversion for link-space anisotropic geometry refinement."""
import itertools,math
import numpy as np
import xml.etree.ElementTree as ET

def quaternion_matrix(q):
    q=np.asarray(q,float);q=q/np.linalg.norm(q);w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def convert_scaled_primitive(root,geom,scale,segments=64):
    kind=geom.get('type','sphere');size=np.fromstring(geom.get('size',''),sep=' ')
    if any(geom.get(k) for k in ['fromto','euler','axisangle','xyaxes','zaxis']):raise ValueError('Explicit quaternion required for anisotropic primitive conversion')
    if kind=='box':vertices=np.array(list(itertools.product(*[[-s,s] for s in size])))
    else:
        r=size[0]
        if kind=='cylinder':profile=[(r,-size[1]),(r,size[1])]
        elif kind=='sphere':profile=[(r*math.sin(t),r*math.cos(t)) for t in np.linspace(0,math.pi,33)]
        elif kind=='capsule':profile=[(r*math.sin(t),r*math.cos(t)+(size[1] if math.cos(t)>=0 else -size[1])) for t in np.linspace(0,math.pi,33)]
        else:raise ValueError('Unsupported anisotropic primitive: '+kind)
        vertices=np.array([[rad*math.cos(t),rad*math.sin(t),z] for rad,z in profile for t in np.arange(segments)*2*math.pi/segments])
    q=np.fromstring(geom.get('quat','1 0 0 0'),sep=' ');vertices=(vertices@quaternion_matrix(q).T)*np.asarray(scale)
    vertices=np.unique(np.round(vertices,12),axis=0);name=geom.get('name')+'_anisotropic_mesh'
    if root.find("asset/mesh[@name='"+name+"']") is not None:raise ValueError('Duplicate generated primitive mesh')
    ET.SubElement(root.find('asset'),'mesh',name=name,vertex=' '.join(f'{v:.12g}' for v in vertices.ravel()))
    geom.set('type','mesh');geom.set('mesh',name);geom.set('quat','1 0 0 0');geom.attrib.pop('size',None)
    return name
