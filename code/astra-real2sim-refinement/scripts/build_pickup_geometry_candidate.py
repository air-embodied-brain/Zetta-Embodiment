"""Create paired visual/collision STL plate variants while preserving holes."""
import argparse,json,struct,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from modeling_agent.refinement.data import sha_file
from modeling_agent.storage import atomic_json

def read_stl(path):
    raw=Path(path).read_bytes();n=struct.unpack_from('<I',raw,80)[0]
    if len(raw)!=84+n*50:raise ValueError('Expected binary STL')
    dtype=np.dtype([('normal','<f4',(3,)),('vertices','<f4',(3,3)),('attribute','<u2')])
    return np.frombuffer(raw,offset=84,count=n,dtype=dtype)['vertices'].astype(float)

def write_stl(path,triangles):
    v=np.asarray(triangles);n=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]);length=np.linalg.norm(n,axis=1)
    if np.any(length<1e-15):raise ValueError('Degenerate triangle')
    n/=length[:,None]
    with Path(path).open('wb') as f:
        f.write(b'agent-real2sim paired rack plate geometry'.ljust(80,b' '));f.write(struct.pack('<I',len(v)))
        for normal,tri in zip(n,v):f.write(struct.pack('<12fH',*normal,*tri.ravel(),0))

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--factor',type=float,required=True);a=p.parse_args()
    if not .8<=a.factor<=1.2:raise ValueError('Expected bounded plate thickness factor')
    if a.output.exists() and any(a.output.iterdir()):raise ValueError('Use a new output directory')
    a.output.mkdir(parents=True,exist_ok=True)
    root=ET.parse(a.seed/'scene.xml').getroot();name='rack_single_row_perforated_plate'
    node=root.find("asset/mesh[@name='"+name+"']");tri=read_stl(a.seed/'meshes'/node.get('file'))
    zmin=float(tri[:,:,2].min());zmax=float(tri[:,:,2].max());center=(zmin+zmax)/2
    original_xy=tri[:,:,:2].copy();tri[:,:,2]=center+(tri[:,:,2]-center)*a.factor
    assert np.array_equal(tri[:,:,:2],original_xy)
    path=a.output/(name+'.stl');write_stl(path,tri)
    visual={name:{'path':str(path.resolve()),'sha256':sha_file(path)}};collision={}
    for node in root.findall('asset/mesh'):
        name=node.get('name','')
        if not name.startswith('c_rack_hole_'):continue
        v=np.fromstring(node.get('vertex'),sep=' ').reshape(-1,3)
        if not np.allclose([v[:,2].min(),v[:,2].max()],[zmin,zmax],atol=2e-6):raise ValueError('Collision piece outside plate')
        v[:,2]=center+(v[:,2]-center)*a.factor;hull=ConvexHull(v);triangles=[]
        for face,equation in zip(hull.simplices,hull.equations):
            t=v[face].copy()
            if np.dot(np.cross(t[1]-t[0],t[2]-t[0]),equation[:3])<0:t=t[[0,2,1]]
            triangles.append(t)
        path=a.output/(name+'.stl');write_stl(path,triangles);collision[name]={'path':str(path.resolve()),'sha256':sha_file(path)}
    if not collision:raise ValueError('No paired collision pieces')
    report={'link_id':'yellow_test_tube_rack','factor':a.factor,'original_thickness_m':zmax-zmin,'candidate_thickness_m':(zmax-zmin)*a.factor,
            'center_z_m':center,'xy_and_hole_layout_preserved':True,'collision_piece_count':len(collision),
            'source_mesh_sha256':sha_file(a.seed/'meshes'/'rack_single_row_perforated_plate.stl'),
            'changes':{'mesh_overrides':visual,'collision_overrides':collision},
            'physics_note':'Rack is static in this seed. Other masses and all initial poses remain unchanged.'}
    atomic_json(a.output/'manifest.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='changes'}),flush=True)
if __name__=='__main__':main()
