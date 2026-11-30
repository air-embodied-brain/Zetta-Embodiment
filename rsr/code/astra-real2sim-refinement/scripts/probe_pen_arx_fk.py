#!/usr/bin/env python3
import json, math, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

URDF=Path('/opt/external/ARX_Model/AC one/URDF/extracted/acone/urdf/acone.urdf')
DATA=Path('/opt/zetta-rsr/code/astra-real2sim-refinement/datasets/Pen/episode002')

def rpy(v):
    r,p,y=v; cr, sr=math.cos(r),math.sin(r); cp,sp=math.cos(p),math.sin(p); cy,sy=math.cos(y),math.sin(y)
    return np.array([[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],[sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],[-sp,cp*sr,cp*cr]])
def tf(xyz=(0,0,0), rr=(0,0,0)):
    t=np.eye(4); t[:3,:3]=rpy(rr); t[:3,3]=xyz; return t
def axis_tf(axis,q):
    a=np.asarray(axis,float); a=a/np.linalg.norm(a); x,y,z=a; c=math.cos(q); s=math.sin(q); C=1-c
    R=np.array([[c+x*x*C,x*y*C-z*s,x*z*C+y*s],[y*x*C+z*s,c+y*y*C,y*z*C-x*s],[z*x*C-y*s,z*y*C+x*s,c+z*z*C]])
    t=np.eye(4);t[:3,:3]=R;return t
def parse():
    root=ET.parse(URDF).getroot(); joints={}
    for j in root.findall('joint'):
        org=j.find('origin'); xyz=tuple(map(float,org.get('xyz','0 0 0').split())) if org is not None else (0,0,0); rr=tuple(map(float,org.get('rpy','0 0 0').split())) if org is not None else (0,0,0)
        ax=j.find('axis'); axis=tuple(map(float,ax.get('xyz','0 0 1').split())) if ax is not None else (0,0,1)
        parent=j.find('parent').get('link'); child=j.find('child').get('link'); joints[j.get('name')]={'parent':parent,'child':child,'origin':tf(xyz,rr),'axis':axis,'type':j.get('type')}
    return joints
def chain(joints,side):
    out=[]; parent='base_link'
    for i in range(1,7):
        name=f'{side}_joint{i}' if side=='left' else f'right_joint{10+i}'
        j=joints[name]; assert j['parent']==parent,(name,j['parent'],parent); out.append(j); parent=j['child']
    return out
def pose(joints, vals):
    T=np.eye(4)
    for j,q in zip(joints,vals): T=T@j['origin']@axis_tf(j['axis'],q)
    return T
def quatmat(q):
    w,x,y,z=q; return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def ang(R):
    c=max(-1,min(1,(np.trace(R)-1)/2));return math.degrees(math.acos(c))
def main():
    js=parse(); chains={s:chain(js,s) for s in ('left','right')}
    rows=[json.loads(x) for x in open(DATA/'states.jsonl') if x.strip()]
    result={'mapping':{'left':[f'left_joint{i}' for i in range(1,7)],'right':[f'right_joint{i}' for i in range(11,17)],'gripper_linear':{'sdk_0_width_m':0.0,'sdk_5_width_m':0.044}},'samples':len(rows),'arms':{}}
    for side in ('left','right'):
        errs=[]
        for row in rows[::max(1,len(rows)//100)]:
            q=row['workers'][side]['joints'][:6]; fk=pose(chains[side][:6],q); e=row['workers'][side]['ee_pose']; obs=np.eye(4);obs[:3,:3]=quatmat(e[3:]);obs[:3,3]=e[:3]
            errs.append((float(np.linalg.norm(fk[:3,3]-obs[:3,3])),ang(fk[:3,:3]@obs[:3,:3].T)))
        result['arms'][side]={'position_rmse_m':float(np.sqrt(np.mean(np.array(errs)[:,0]**2))),'position_max_m':float(np.max(np.array(errs)[:,0])),'orientation_rmse_deg':float(np.sqrt(np.mean(np.array(errs)[:,1]**2))),'orientation_max_deg':float(np.max(np.array(errs)[:,1])),'note':'FK is in URDF base_link; no BA/TCP correction applied in this raw probe.'}
    out=Path('runs/pen-episode002-full/fk_probe.json');out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
