"""Full original gate plus independent frozen rear-instance mask gate."""
import argparse,copy,json,multiprocessing,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2,numpy as np,mujoco
from scripts.refine_rear_instance_masks import ROOT,RUN,OUT,BASE,TARGETS
from scripts.fit_rear_instance_scene import read,ids,score,aggregate
from modeling_agent.refinement.cli import submit,verify_protocol
from modeling_agent.refinement.scene import apply_patch,digest
from modeling_agent.refinement.data import read_episodes,frames,sha_file
from modeling_agent.refinement.runtime import Simulator
from modeling_agent.refinement.evaluation import renderer_for
from modeling_agent.storage import atomic_json
WORK=OUT / os.environ.get('REAR_INSTANCE_ATTEMPT','')
COMPARISON_REVISION=os.environ.get('REAR_COMPARISON_REVISION',BASE)
COMPARISON_REQUEST=os.environ.get('REAR_COMPARISON_REQUEST','request_000028')

def submit_fit():
    state=read(RUN/'state.json');canonical=read(RUN/'revisions'/state['accepted_revision']/'scene.json')
    candidate=read(WORK/'candidate/scene.json')
    operations=[]
    lookup={l['id']:l for l in canonical['links']}
    for link in candidate['links']:
        for section in ['geo','texture','physics']:
            if lookup[link['id']][section]!=link[section]:
                operations.append({'target':link['id'],'section':section,'changes':link[section]})
    response={'request_id':state['pending_request'],'base_revision':state['accepted_revision'],
      'rationale':'User requests wider third/fourth rear tubes and lower blue third-tube appearance, prioritize separate frozen real-only object masks. Left two retain requested 13 mm; poses/cameras/controller/lighting and physics prior unchanged from exact-diameter test. Full unchanged original gate and supplementary instance gate are both required and reported separately.',
      'evidence':[str(OUT/'mask_protocol.json'),str(OUT/'fit_trials.json'),str(WORK/'selection.json')],
      'hypotheses':[{'diagnosis':'Two rear silhouettes are too narrow; blue visible surface needs axial extent/appearance refinement. Current supervising Codex session authored bounded candidates, no model API/CLI subprocess.'}],
      'operations':operations}
    selection=read(WORK/'selection.json')
    if selection.get('explicit_user_dimensions'):
        response['rationale']=selection['user_instruction']
        response['evidence']=[str(WORK/'selection.json')]
        response['hypotheses']=[{'diagnosis':selection['user_instruction'],'type':'explicit_user_dimensions_no_parameter_search'}]
    assert digest(apply_patch(canonical,response))==digest(candidate)
    atomic_json(WORK/'submission.json',{'request':state['pending_request'],'candidate_revision':digest(candidate),'canonical_base_revision':state['accepted_revision']})
    atomic_json(WORK/'response.json',response)
    submit(RUN,WORK/'response.json')

CACHE={}
def initialize(queue):
    os.environ['MUJOCO_EGL_DEVICE_ID']=str(queue.get(timeout=20));cv2.setNumThreads(2)

def temporal_one(episode):
    submission=read(WORK/'submission.json');eid=episode['index'];obs=OUT/'annotations'/f'episode_{eid:06d}.npz'
    z=np.load(obs);rm=np.unpackbits(z['packed_masks'],axis=-1,count=320).astype(bool)
    support=np.unpackbits(z['packed_support'],axis=-1,count=320).astype(bool);valid=z['valid']
    poses=read(RUN/'observations'/f'episode_{eid:06d}'/'initial_state.json')['poses']
    dest=WORK/'temporal'/f'episode_{eid:06d}';dest.mkdir(exist_ok=True,parents=True)
    sims=[];allrows=[[],[]];metrics=[[],[]]
    cases=[('before',COMPARISON_REVISION,COMPARISON_REQUEST),('after',submission['candidate_revision'],submission['request'])]
    for label,rev,request in cases:
        scene=read(RUN/'revisions'/rev/'scene.json');sim=Simulator(scene,RUN/'revisions'/rev/'scene.xml')
        sim.reset(episode['state'][0],poses,episode_index=eid);renderer,option=renderer_for(sim)
        roll=np.load(RUN/'evaluations'/request/f'episode_{eid:06d}'/'rollout.npz')
        assert np.array_equal(roll['actions'],episode['action'])
        assert np.allclose(roll['time'],episode['time'])
        sims.append((sim,renderer,option,ids(sim),roll))
    qa=[]
    try:
        for i,rgb in frames(episode,'front'):
            if not valid[i].any():continue
            renders=[]
            for k,(sim,r,o,groups,roll) in enumerate(sims):
                sim.data.qpos[:]=roll['qpos'][i];mujoco.mj_forward(sim.model,sim.data)
                overlap,p,c,syn,sm=score(sim,r,o,groups,rgb,rm[i],valid[i],support[i])
                row={'frame':i,'iou':overlap,'photo':p,'blue_color_iou':c}
                allrows[k].append(row);metrics[k].append([i]+[np.nan if x is None else x for x in overlap]+[np.nan if c is None else c,p['psnr'],p['mse']])
                renders.append((syn,sm))
            if i in [0,episode['length']-1]:
                row=[]
                for im in [rgb,renders[0][0],renders[1][0]]:
                    row.append(cv2.resize(im[8:112,120:224],(312,312),interpolation=cv2.INTER_NEAREST))
                result=np.concatenate(row,axis=1);result=cv2.copyMakeBorder(result,24,0,0,0,cv2.BORDER_CONSTANT)
                cv2.putText(result,f'ep {eid} frame {i} | real / before / after',(6,17),0,.5,(255,255,255),1);qa.append(result)
                overlays=[]
                for k in range(2):
                    im=rgb.copy()
                    for j in range(2):
                        if not valid[i,j]:continue
                        a=rm[i,j]&support[i];b=renders[k][1][j]&support[i]
                        im[a]=[30,240,30];im[b]=[240,30,240];im[a&b]=[250,250,250]
                    overlays.append(cv2.resize(im[8:112,120:224],(312,312),interpolation=cv2.INTER_NEAREST))
                ol=np.concatenate([cv2.resize(rgb[8:112,120:224],(312,312),interpolation=cv2.INTER_NEAREST)]+overlays,axis=1)
                ol=cv2.copyMakeBorder(ol,24,0,0,0,cv2.BORDER_CONSTANT)
                cv2.putText(ol,'green real / magenta sim / white overlap',(6,17),0,.5,(255,255,255),1);qa.append(ol)
    finally:
        for sim,r,o,g,roll in sims:r.close()
    if qa:cv2.imwrite(str(dest/'comparison.jpg'),cv2.cvtColor(np.concatenate(qa),cv2.COLOR_RGB2BGR))
    summaries=[aggregate(rows) for rows in allrows]
    np.savez_compressed(dest/'metrics.npz',before=metrics[0],after=metrics[1],valid=valid,changed_fraction=z['changed_fraction'])
    result={'episode':eid,'frames':episode['length'],'valid_frames':valid.sum(axis=0).tolist(),'before':summaries[0],'after':summaries[1],'annotation_sha256':sha_file(obs)}
    atomic_json(dest/'summary.json',result);print('TEMPORAL',eid,summaries[0]['iou'],summaries[1]['iou'],flush=True)
    return result

def temporal():
    protocol=read(OUT/'mask_protocol.json')
    for name,h in protocol['annotation_hashes'].items():assert sha_file(OUT/'annotations'/name)==h
    es=read_episodes(read(RUN/'config.json')['dataset'],list(range(30)))
    context=multiprocessing.get_context('spawn');queue=context.Queue()
    for dev in [0,1,0,1]:queue.put(dev)
    try:
        with ProcessPoolExecutor(max_workers=4,mp_context=context,initializer=initialize,initargs=(queue,)) as pool:items=list(pool.map(temporal_one,es))
    finally:queue.close();queue.join_thread()
    means={label:{'iou':np.mean([r[label]['iou'] for r in items],axis=0).tolist(),'blue_color_iou':float(np.mean([r[label]['blue_color_iou'] for r in items])),
          'psnr':float(np.mean([r[label]['psnr'] for r in items]))} for label in ['before','after']}
    failures=[]
    for k in range(2):
        if means['after']['iou'][k]<means['before']['iou'][k]+.01:failures.append('insufficient_target_improvement:'+TARGETS[k])
    if means['after']['blue_color_iou']<means['before']['blue_color_iou']-.01:failures.append('blue_regression')
    for r in items:
        if any(r['after']['iou'][k]<r['before']['iou'][k]-.025 for k in range(2)):failures.append('episode_mask_regression:'+str(r['episode']))
    submission=read(WORK/'submission.json');original=read(RUN/'requests'/submission['request']/'gate.json')
    physics=[x for x in original['reasons'] if x.startswith(('penetration','physics','state_injection','actuator'))]
    guards=[x for x in original['reasons'] if x!='insufficient_improvement']
    result={'comparison_revision':COMPARISON_REVISION,'comparison_request':COMPARISON_REQUEST,'means':means,'episodes':items,'mask_gate_passed':not failures,'mask_gate_failures':failures,
      'thresholds':{'minimum_each_target_mean_iou_gain':.01,'max_episode_iou_regression':.025,'max_blue_iou_regression':.01},
      'physical_guardrails_passed':not physics,'physical_failures':physics,'original_global_gate':original,
      'original_non_improvement_guard_failures':guards,
      'adoptable_for_user_objective':not failures and not guards,
      'scope':'All 30 development episodes; fixed real-only front upper visible region masks; fully occluded frames excluded by frozen real-image change heuristic. Not full 3D silhouette ground truth or held-out validation.'}
    atomic_json(WORK/'targeted_gate.json',result);verify_protocol(RUN);print('TARGETED_GATE',means,failures,physics,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['submit','temporal']);a=p.parse_args()
    if a.mode=='submit':submit_fit()
    else:temporal()
if __name__=='__main__':main()
