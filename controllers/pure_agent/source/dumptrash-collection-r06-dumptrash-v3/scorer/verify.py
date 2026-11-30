import json, sys
from pathlib import Path
import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

snapshot, frame = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
episode = Path(snapshot['episode'])
contract = json.loads((episode/'THREE_PAPER_CONTRACT.json').read_text())
scene = json.loads((episode/'isaacsim.json').read_text())
stage = Usd.Stage.Open(str(episode/scene['stage']))
cache = UsdGeom.XformCache()

def world(path):
    return np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)))

def mesh(path):
    return np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath(path)).GetPointsAttr().Get())

def transform(points, matrix):
    return (np.c_[points, np.ones(len(points))]@matrix)[:,:3]

binpath=contract['destination']; inv=np.linalg.inv(world(binpath))
planes=[]
for i in range(24):
    path=f'{binpath}/WallCollision_{i:02d}'
    wall=transform(mesh(path),world(path)@inv)
    bottom,top=[level[np.argsort(np.linalg.norm(level[:,:2],axis=1))[:2]] for level in (wall[wall[:,2]<.1],wall[wall[:,2]>.1])]
    origin=bottom[0]; normal=np.cross(bottom[1]-origin,top[0]-origin)
    normal*=np.sign(normal[:2]@origin[:2]); normal/=np.linalg.norm(normal)
    planes.append((origin,normal))

papers={}; hulls={}
for name in contract['targets']:
    data=snapshot['rigid'][name]
    q=np.array(data['quaternion_wxyz']); pose=np.array(data['position_m'])
    path=name+'/PaperHull'; hull=transform(mesh(path),world(path)@np.linalg.inv(world(name)))
    local=transform(hull@Rotation.from_quat(q[[1,2,3,0]]).as_matrix().T+pose,inv)
    margin=float(min(np.min(-((local-origin)@normal)) for origin,normal in planes)); low,high=map(float,(local[:,2].min(),local[:,2].max()))
    speed,spin=[float(np.linalg.norm(v)) for v in np.split(np.asarray(data["velocity"]),2)]
    papers[name]={'wall_margin_m':margin,'min_z_m':low,'max_z_m':high,'linear_speed_m_s':speed,'angular_speed_rad_s':spin,
                  'contained':margin>=-.002 and .010<=low<=.295 and high<=.314,'stable':speed<=.010 and spin<=.2,'floor_supported':.010<=low<=.023}
    hulls[name]=local

# An elevated settled hull must have a geometrically close support chain to the bin floor.
supported={name for name,d in papers.items() if d['floor_supported'] and d['contained'] and d['stable']}
for _ in range(len(papers)):
    for name,hull in hulls.items():
        d=papers[name]
        if name in supported or not (d['contained'] and d['stable']): continue
        for lower in supported.copy():
            upper_low=hull[hull[:,2]<d['min_z_m']+.013]; lower_hull=hulls[lower]
            dz=upper_low[:,None,2]-lower_hull[None,:,2]
            dxy=np.linalg.norm(upper_low[:,None,:2]-lower_hull[None,:,:2],axis=2)
            if np.any((dz>-.007)&(dz<.018)&(dxy<.025)):
                supported.add(name); d['supported_by']=lower; break
for name,d in papers.items(): d['supported']=name in supported
state=frame.get('metadata',frame)['robot_state']; wrist=state['eef']['left']['pose_world']['position_m']; gap=state['grippers']['left']['joint_separation_m']
rim=transform(np.array([[0,0,.319]]),world(binpath))[0,2]; clearance=float(wrist[2]-.25-rim)
result={'layout':contract['layout'],'frame_id':frame['frame_id'],'steps':snapshot['steps'],'papers':papers,'jaw_separation_m':gap,'clearance_m':clearance,'released_and_clear':gap>=.075 and clearance>=.08}
result['deposited']=sum(d['contained'] and d['stable'] and d['supported'] for d in papers.values());result['physical_pass']=result['deposited']==3 and result['released_and_clear']
print(json.dumps(result,indent=2))
