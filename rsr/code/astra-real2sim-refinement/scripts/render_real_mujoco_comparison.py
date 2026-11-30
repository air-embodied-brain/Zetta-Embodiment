"""Render timestamp-aligned real/MuJoCo rows from a fixed solved rollout."""
import argparse,json
from pathlib import Path
import av,cv2,mujoco,numpy as np
from modeling_agent.storage import atomic_json
from modeling_agent.refinement.data import read_episodes,frames,VIEWS,sha_file
from modeling_agent.refinement.evaluation import Video,renderer_for,render_view
from modeling_agent.refinement.runtime import Simulator
from modeling_agent.refinement.observations import SCOPES,geom_ids

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--state-file',type=Path,required=True);p.add_argument('--episode',type=int,default=0)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.run=a.run.resolve();a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=True)
    state=json.loads(a.state_file.read_text());revision=a.run/'revisions'/state['accepted_revision']
    cfg=json.loads((a.run/'config.json').read_text());e=read_episodes(cfg['dataset'],[a.episode])[0]
    source=Path(state['accepted_evaluation'])/f'episode_{a.episode:06d}'
    z=np.load(source/'rollout.npz');n=len(z['time']);assert n==len(e['state'])
    scene=json.loads((revision/'scene.json').read_text());sim=Simulator(scene,revision/'scene.xml')
    poses=json.loads((a.run/'observations'/f'episode_{a.episode:06d}'/'initial_state.json').read_text())['poses']
    sim.reset(e['state'][0],poses,episode_index=a.episode)
    renderer,option=renderer_for(sim);ids=[geom_ids(sim.model,scope) for scope in SCOPES]
    real={v:iter(frames(e,v)) for v in VIEWS};tmp=a.output/'.real_mujoco.mp4';writer=Video(tmp,960,480,30)
    selected=[]
    try:
        for i in range(n):
            sim.data.qpos[:]=z['qpos'][i];sim.data.qvel[:]=z['qvel'][i];mujoco.mj_forward(sim.model,sim.data)
            rr=[];ss=[]
            for v in ['front','left','right']:
                index,rgb=next(real[v]);assert index==i
                rendered,_=render_view(renderer,option,sim,v,ids);rr.append(rgb);ss.append(rendered)
            top=np.concatenate(rr,axis=1);bottom=np.concatenate(ss,axis=1)
            for row,label in [(top,'REAL'),(bottom,'MUJOCO: solved action replay')]:
                cv2.rectangle(row,(0,0),(959,25),(20,20,20),-1)
                cv2.putText(row,f'{label} | front / left / right | frame {i:03d} | {i/30:.2f}s',
                    (8,18),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1,cv2.LINE_AA)
            combined=np.concatenate([top,bottom],axis=0);writer.write(combined)
            if i in {0,n//2,n-1}:selected.append(combined.copy())
            if i==n//2:cv2.imwrite(str(a.output/'preview.jpg'),cv2.cvtColor(combined,cv2.COLOR_RGB2BGR))
    finally:writer.close();renderer.close()
    with av.open(str(tmp)) as video:count=sum(1 for _ in video.decode(video=0))
    assert count==n;tmp.replace(a.output/'real_mujoco.mp4')
    cv2.imwrite(str(a.output/'contact_sheet.jpg'),cv2.cvtColor(np.concatenate(selected,axis=1),cv2.COLOR_RGB2BGR))
    atomic_json(a.output/'manifest.json',{'episode':a.episode,'revision':state['accepted_revision'],
        'frames':n,'fps':30,'width':960,'height':480,'rows':['real','mujoco'],
        'columns':['front','left','right'],'state_snapshot':str(a.state_file.resolve()),
        'scene_spec_sha256':sha_file(revision/'scene.json'),'mjcf_sha256':sha_file(revision/'scene.xml'),
        'rollout_sha256':sha_file(source/'rollout.npz'),'video_sha256':sha_file(a.output/'real_mujoco.mp4'),
        'physical_state_source':str(source/'rollout.npz'),'rendered_from_saved_action_driven_solver_states':True,
        'alignment':'Same dataset frame index in every column; no time warp or object-pose injection.',
        'metrics_source':'Uncompressed MuJoCo gate frames, not this annotated encoded video.'})
    print('VERIFIED_REAL_MUJOCO_VIDEO',count,flush=True)
if __name__=='__main__':main()
