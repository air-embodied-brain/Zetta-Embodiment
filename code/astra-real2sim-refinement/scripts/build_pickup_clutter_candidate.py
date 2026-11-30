"""Agent-authored approximate assets, located using first-frame front-view annotations."""
import json,copy,math,struct,argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from modeling_agent.refinement.scene import digest
from modeling_agent.refinement.runtime import Simulator
from modeling_agent.refinement.data import read_episodes,sha_file

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'assets'/'pickup_clutter';OUT.mkdir(exist_ok=True)

def lathe(name,profile,segments=64):
    points=np.array([[r*math.cos(t),r*math.sin(t),z] for r,z in profile for t in np.arange(segments)*2*math.pi/segments]);faces=[]
    for row in range(len(profile)-1):
        for k in range(segments):
            a=row*segments+k;b=row*segments+(k+1)%segments;c=b+segments;d=a+segments;faces.extend([(a,b,c),(a,c,d)])
    path=OUT/(name+'.stl')
    with path.open('wb') as f:
        f.write(b'agent authored surface of revolution'.ljust(80,b' '));f.write(struct.pack('<I',len(faces)))
        for face in faces:
            p=points[list(face)];normal=np.cross(p[1]-p[0],p[2]-p[0]);normal/=max(np.linalg.norm(normal),1e-15);f.write(struct.pack('<12fH',*normal,*p.flatten(),0))
    return path

BOWL=lathe('ceramic_bowl',[(0,.002),(.020,.002),(.039,.012),(.044,.025),(.041,.025),(.036,.014),(.018,.005),(0,.005)])
JAR=lathe('glass_jar',[(0,.002),(.035,.002),(.040,.012),(.040,.065),(.025,.085),(.025,.105),(.022,.105),(.022,.085),(.037,.065),(.037,.012),(.032,.005),(0,.005)])

def make_link(name,mass,extent):
    return {'id':name,'parent':None,'geo':{'scale':[1.,1.,1.],'mesh_overrides':{},'collision_overrides':{}},'texture':{'parts':[]},'physics':{'mass_kg':mass,'friction':None,'solref':None},'rest_pose':{'position':[.2,.2,.003],'quaternion_wxyz':[1,0,0,0]},'dynamic':True,'collision_geoms':[],'procedural':{'parts':[],'inertia_box_half_size':extent,'center_of_mass':[0,0,extent[2]],'prior':'Approximate rigid geometry and box inertia; not measured. Balance pans rigidly joined because task does not actuate balance.'}}

def part(link,label,kind,size,pos,rgba,role='visual',path=None):
    name=('v_' if role=='visual' else 'c_')+link['id']+'_'+label;p={'name':name,'type':kind,'role':role,'position':pos}
    if path:p.update(path=str(path),sha256=sha_file(path))
    else:p['size']=size
    link['procedural']['parts'].append(p)
    if role=='visual':link['texture']['parts'].append({'geom':name,'mesh':name+'_mesh' if path else None,'blender_object':name,'rgba':rgba,'roughness':.4 if rgba[3]==1 else .12,'metallic':0.})
    else:link['collision_geoms'].append(name)

def both(link,label,kind,size,pos,rgba):
    part(link,label,kind,size,pos,rgba);part(link,label,kind,size,pos,rgba,role='collision')

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    state=json.loads((a.run/'state.json').read_text());scene=json.loads((a.run/'revisions'/state['accepted_revision']/'scene.json').read_text());sim=Simulator(scene,a.run/'revisions'/state['accepted_revision']/'scene.xml')
    white=[.82,.84,.78,1];steel=[.24,.3,.23,1]
    balance=make_link('laboratory_balance',.9,[.12,.055,.075]);both(balance,'base','box',[.10,.045,.012],[0,0,.012],steel);both(balance,'stem','cylinder',[.004,.048],[0,0,.072],[.5,.5,.48,1]);both(balance,'beam','box',[.082,.004,.003],[0,0,.115],[.4,.4,.38,1])
    for i,x in enumerate([-.075,.075]):
        both(balance,f'pan_support_{i}','cylinder',[.003,.012],[x,0,.127],steel)
        part(balance,f'pan_{i}','mesh',None,[x,0,.139],white,path=BOWL);part(balance,f'pan_base_{i}','cylinder',[.042,.005],[x,0,.145],white,role='collision')
    bowl=make_link('ceramic_bowl',.05,[.044,.044,.015]);part(bowl,'surface','mesh',None,[0,0,0],white,path=BOWL);part(bowl,'base','cylinder',[.019,.002],[0,0,.002],white,role='collision')
    for i in range(12):
        theta=i*2*math.pi/12;part(bowl,f'rim_{i}','sphere',[.008],[.035*math.cos(theta),.035*math.sin(theta),.018],white,role='collision')
    brown=make_link('brown_round_holder',.15,[.047,.047,.024]);both(brown,'body','cylinder',[.047,.021],[0,0,.021],[.33,.25,.19,1])
    for i in range(7):
        theta=i*2*math.pi/7;part(brown,f'hole_appearance_{i}','cylinder',[.005,.0005],[.028*math.cos(theta),.028*math.sin(theta),.0425],[.08,.055,.04,1])
    cyan=make_link('cyan_accessory_box',.04,[.027,.02,.017]);both(cyan,'body','box',[.025,.018,.014],[0,0,.014],[.018,.14,.19,1])
    bottle=make_link('small_reagent_bottle',.06,[.023,.023,.04]);both(bottle,'body','cylinder',[.019,.027],[0,0,.027],[.07,.025,.016,1]);both(bottle,'lid','cylinder',[.015,.009],[0,0,.063],[.025,.022,.02,1]);part(bottle,'label','cylinder',[.0193,.01],[0,0,.025],[.65,.45,.48,1])
    jar=make_link('transparent_glass_jar',.09,[.04,.04,.055]);part(jar,'surface','mesh',None,[0,0,0],[.55,.64,.64,.18],path=JAR);part(jar,'base','cylinder',[.035,.002],[0,0,.002],[0,0,0,1],role='collision')
    for i in range(16):
        theta=i*2*math.pi/16;part(jar,f'wall_{i}','capsule',[.006,.036],[.034*math.cos(theta),.034*math.sin(theta),.04],[0,0,0,1],role='collision')
    links=[balance,bowl,brown,cyan,bottle,jar]
    # First-frame pixel coordinates only, (foot/center u,v); no later frames used.
    points={21:[[55,121],[77,193],[226,65],[94,77],[128,139],[266,169],[189,194]],22:[[55,121],[77,193],[226,65],[94,77],[69,143],[160,227],[303,174]],23:[[70,161],[77,193],[226,65],[94,77],[246,98],[16,170],[302,173]],24:[[77,141],[253,120],[226,65],[94,77],[84,177],[159,228],[295,173]],25:[[77,141],[170,158],[226,65],[94,77],[84,177],[159,228],[249,103]],26:[[77,141],[294,125],[226,65],[94,77],[243,89],[274,103],[126,195]],27:[[77,141],[268,209],[226,65],[94,77],[240,90],[135,203],[213,78]],28:[[65,145],[269,208],[226,65],[94,77],[116,211],[256,111],[206,83]],29:[[72,161],[253,177],[296,112],[94,77],[184,237],[282,100],[243,69]]}
    cfg=json.loads((a.run/'config.json').read_text());episodes=read_episodes(cfg['dataset'],cfg['episodes']);initials={}
    annotations={'source':'Current Codex session visual inspection of frame 0 front camera; approximate contact-plane ray intersections','source_frames':[0],'pixel_points':points,'link_order':[x['id'] for x in links]+['glass_beaker'],'uncertainty':'Single-view height/scale and occluded items remain uncertain; all proposals require gate.'}
    (OUT/'first_frame_annotations.json').write_text(json.dumps(annotations,indent=2))
    heights=[.02,.02,.025,.015,.01,.015,.015]
    for e in episodes:
        sim.reset(e['state'][0]);c=sim.model.camera('front_cam').id;origin=sim.data.cam_xpos[c];rotation=sim.data.cam_xmat[c].reshape(3,3);f=240/(2*np.tan(np.deg2rad(sim.model.cam_fovy[c])/2))
        def unproject(uv,z):
            ray=rotation@np.array([(uv[0]-160)/f,-(uv[1]-120)/f,-1.]);return origin+ray*((z-origin[2])/ray[2])
        poses={}
        for j,link in enumerate(links):
            if e['index']<21:pose={**link['rest_pose'],'present':False}
            else:
                uv=points[e['index']][j];position=unproject(uv,heights[j]);position[2]=.003
                vector=np.array([0,-40]) if j==0 and 24<=e['index']<=27 else np.array([40,0]);direction=unproject(np.array(uv)+vector,heights[j])-unproject(uv,heights[j]);yaw=math.atan2(direction[1],direction[0]);pose={'position':position.tolist(),'quaternion_wxyz':Rotation.from_euler('z',yaw).as_quat(scalar_first=True).tolist(),'present':True}
                # Jar position at episode 29 is uncertain / possibly occluded: retained as an explicit hypothesis.
            poses[link['id']]=pose
        if e['index']>=21:
            p=unproject(points[e['index']][-1],heights[-1]);p[2]=.003;poses['glass_beaker']={'position':p.tolist(),'quaternion_wxyz':[1,0,0,0],'present':True}
        initials[str(e['index'])]={'source_frames':[0],'evidence':str(OUT/'first_frame_annotations.json'),'poses':poses}
    operations=[{'target':'add_link','link':l} for l in links]+[{'target':'episode_initialization','changes':initials}]
    plan={'base_revision':digest(scene),'rationale':'Episodes 21-29 visibly contain six missing classes of clutter. Add shared approximate rigid assets and first-frame-only placements, including moving the existing beaker. This is an unvalidated structural candidate, not measured scene recovery.','cases':[{'id':'clutter_addition','mode':'physics','operations':operations}]}
    a.output.write_text(json.dumps(plan,indent=2));print('BUILT',len(links),'shared links; 30 episode initializations')
if __name__=='__main__':main()
