"""Read-only post-run validator. Never loaded in the controller process."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, UsdPhysics

base = Path(__file__).resolve().parent
rax = base.parents[1]

def read(path):
    return json.loads(path.read_text())

def measure(name):
    root=rax/'runtime'/name
    trial=base/'trials'/name
    h=read(root/'host.json')
    result={'name':name,'scene':name.split('-')[-1],'host_status':h['status']}
    if h['status']!='closed':
        return result
    report=read(trial/'controller-report.json') if (trial/'controller-report.json').exists() else {}
    snap=read(root/'last-end-scene.json')
    evaluation=read(root/'trial-result.json')['evaluation']
    out=json.loads(read(trial/'external-evaluation.json')['content'][0]['text'])
    assert evaluation==out==snap['evaluation']
    scene=Path(h['episode'])
    board=np.load(scene/'initial_ink.npz')['board']
    stage=Usd.Stage.Open(str(scene/'rax_ink_scene.usd'))
    prim=stage.GetPrimAtPath('/Task/SpongeEraser')
    x=UsdGeom.XformCache()
    inverse=np.linalg.inv(np.array(x.GetLocalToWorldTransform(prim)).T)
    points=[]
    for p in Usd.PrimRange(prim):
        if p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI):
            pts=np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get())
            xf=inverse @ np.array(x.GetLocalToWorldTransform(p)).T
            points.extend(pts@xf[:3,:3].T+xf[:3,3])
    ob=snap['rigid']['/Task/SpongeEraser']
    pts=Rotation.from_quat(ob['quaternion_wxyz'],scalar_first=True).apply(points)+ob['position_m']
    clearance=float(np.min((pts-board[:3,3])@board[:3,0]))
    events=root/'self-collision.jsonl'
    collisions=[json.loads(l) for l in events.read_text().splitlines()] if events.is_file() else []
    final_name=report.get('frame','').rsplit(':',1)[-1]
    if final_name.isdigit():
        front=root/'agent-workspace/runtime/frames'/f'{int(final_name):08d}'/'front_rgb.png'
    else:front=None
    result.update(controller_sha256=(trial/'controller.sha').read_text().split()[0],
                  report=report,evaluation=evaluation,contact_hull_clearance_m=clearance,
                  worst_self_collision_m=float(min((p['minimum_separation_m'] for p in collisions),default=0)),
                  self_collision_events=len(collisions),front_after=str(front) if front else None,
                  end_state=str(root/'last-end-scene.json'))
    result['qualified']=bool(report.get('status')=='observed_sequence_complete'
                            and evaluation['success'] and clearance>.010)
    return result

if __name__=='__main__':
    for name in sys.argv[1:]:
        try:
            print(json.dumps(measure(name)),flush=True)
        except (ValueError,KeyError,FileNotFoundError) as error:
            print(json.dumps(dict(name=name,error=str(error))),flush=True)
