"""Bounded supervisor proposals, immutable-robot checks and all-episode gates."""
import argparse
import copy
import json
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pickup_locked_refinement import (ROOT,RUN,BASE,read,write,digest,robot_lock,camera_lock,
    evaluate,physics_key,numbers,save_xml)

from modeling_agent.service.geometry import CANDIDATE_SCHEMA, recenter_visual_geoms

DEFAULT={**{f'{c}_label_z':0. for c in ('green','blue','pink')},
         **{f'{c}_label_height':1. for c in ('green','blue','pink')},
         **{f'{c}_color_scale':1. for c in ('green','blue','pink')},
         'ambient_delta':0.,'diffuse_scale':1.,'wall_scale':1.,'table_scale':1.,
         'pink_friction':.8,'pink_mass_scale':1.,'pink_radius_scale':1.,'green_radius_scale':1.}


def scale_body(root,name,scale,mass_scale=1.,friction=None):
    assert not name.startswith(('left_','right_'))
    b=next(b for b in root.findall('.//body') if b.get('name')==name)
    if scale==1 and mass_scale==1 and (friction is None or all(
        float(g.get('friction','.8 .0001 .00001').split()[0])==friction
        for g in b.findall('geom') if g.get('group')!='2')):
        return
    meshes={m.get('name'):m for m in root.findall('asset/mesh')}
    for g in b.findall('geom'):
        pos=np.fromstring(g.get('pos','0 0 0'),sep=' ');pos[:2]*=scale;g.set('pos',numbers(pos))
        if g.get('mesh'):
            mesh=meshes[g.get('mesh')];s=np.fromstring(mesh.get('scale','1 1 1'),sep=' ');s[:2]*=scale;mesh.set('scale',numbers(s))
        elif g.get('type')=='sphere' and scale!=1:
            r=float(g.get('size'));g.set('type','ellipsoid');g.set('size',numbers([r*scale,r*scale,r]))
        elif g.get('type') in ('cylinder','capsule'):
            size=np.fromstring(g.get('size'),sep=' ');size[0]*=scale;g.set('size',numbers(size))
        if friction is not None and (int(g.get('contype','1')) or int(g.get('conaffinity','1'))):
            f=np.fromstring(g.get('friction','.8 .0001 .00001'),sep=' ');f[0]=friction;g.set('friction',numbers(f))
    inertial=b.find('inertial')
    if inertial is not None:
        factor=scale**2*mass_scale
        inertial.set('mass',numbers([float(inertial.get('mass'))*factor]))
        pos=np.fromstring(inertial.get('pos','0 0 0'),sep=' ');pos[:2]*=scale;inertial.set('pos',numbers(pos))
        if 'fullinertia' in inertial.attrib:
            a=np.fromstring(inertial.get('fullinertia'),sep=' ')
            I=np.array([[a[0],a[3],a[4]],[a[3],a[1],a[5]],[a[4],a[5],a[2]]])
            second=np.trace(I)/2*np.eye(3)-I;A=np.diag([scale,scale,1.]);second=A@second@A.T
            I=(np.trace(second)*np.eye(3)-second)*factor
            inertial.set('fullinertia',numbers([I[0,0],I[1,1],I[2,2],I[0,1],I[0,2],I[1,2]]))
        else:
            assert scale==1.,'Nontrivial eigenframe scaling requires full tensor'
            inertial.set('diaginertia',numbers(np.fromstring(inertial.get('diaginertia'),sep=' ')*factor))


def make_candidate(params, *, preserve_base_friction=False):
    base=RUN/'base';key=digest({'candidate_schema':CANDIDATE_SCHEMA,'anchor':None,'parameters':params});out=RUN/'candidates'/key
    if (out/'scene/scene.xml').exists():return out
    (out/'scene').mkdir(parents=True,exist_ok=True)
    for name in ('episodes','reference'):(out/name).symlink_to(base/name,target_is_directory=True)
    (out/'scene/assets').symlink_to(base/'scene/assets',target_is_directory=True)
    cfg=read(base/'runtime_config.json');cfg['scene_revision']=key;write(out/'runtime_config.json',cfg)
    root=ET.parse(base/'scene/scene.xml').getroot()
    model=mujoco.MjModel.from_xml_path(str(base/'scene/scene.xml'))
    scale_body(root,'pink_labelled_target_tube',params['pink_radius_scale'],params['pink_mass_scale'],None if preserve_base_friction else params['pink_friction'])
    scale_body(root,'green_labelled_tube',params['green_radius_scale'])
    mats={m.get('name'):m for m in root.findall('asset/material')}
    meshes={m.get('name'):m for m in root.findall('asset/mesh')}
    for color in ('green','blue','pink'):
        meshname=color+'_external_band';g=next(g for g in root.findall('.//geom') if g.get('name')=='v_'+meshname)
        mesh=meshes[meshname];height=params[color+'_label_height'];s=np.fromstring(mesh.get('scale','1 1 1'),sep=' ')
        s[2]*=height;mesh.set('scale',numbers(s))
        pos=np.fromstring(g.get('pos','0 0 0'),sep=' ')
        pos[2]+=params[color+'_label_z']
        g.set('pos',numbers(pos))
        material=mats[meshname+'_material'];rgba=np.fromstring(material.get('rgba'),sep=' ')
        rgba[:3]=np.clip(rgba[:3]*params[color+'_color_scale'],0,1);material.set('rgba',numbers(rgba))
    for obj,param in [('white_laboratory_wall','wall_scale'),('black_laboratory_table','table_scale')]:
        mat=mats[obj+'_material'];rgba=np.fromstring(mat.get('rgba'),sep=' ');rgba[:3]=np.clip(rgba[:3]*params[param],0,1);mat.set('rgba',numbers(rgba))
    head=root.find('visual/headlight')
    head.set('ambient',numbers(np.clip(np.fromstring(head.get('ambient'),sep=' ')+params['ambient_delta'],0,1)))
    head.set('diffuse',numbers(np.clip(np.fromstring(head.get('diffuse'),sep=' ')*params['diffuse_scale'],0,1)))
    save_xml(root,out/'scene/scene.xml')
    resized=mujoco.MjModel.from_xml_path(str(out/'scene/scene.xml'))
    offsets={'v_'+c+'_external_band':params[c+'_label_z'] for c in ('green','blue','pink')}
    radial={'v_pink_external_band':params['pink_radius_scale'],'v_green_external_band':params['green_radius_scale']}
    centres=recenter_visual_geoms(root,model,resized,offsets,radial)
    save_xml(root,out/'scene/scene.xml')
    final_model=mujoco.MjModel.from_xml_path(str(out/'scene/scene.xml'))
    for name,centre in centres.items():
        if not np.allclose(final_model.geom_pos[final_model.geom(name).id],centre,atol=1e-9,rtol=0):
            raise ValueError('Visual label centre changed during extent parameterization')
    locks=read(RUN/'locks.json')
    assert robot_lock(out/'scene/scene.xml',cfg)==locks['robot']
    assert camera_lock(out/'scene/scene.xml')==locks['cameras']
    write(out/'parameters.json',params)
    return out


def gate(before,after,probe=False):
    p=read(RUN/'protocol.json')['gate'];reasons=[]
    if not np.isfinite([before['mean_loss'],after['mean_loss'],after['psnr'],after['ssim']]).all():
        return dict(passed=False,reasons=['nonfinite score'],mean_improvement=None)
    if before['protocol_sha256']!=after['protocol_sha256']:reasons.append('protocol changed')
    for k in ('robot_lock','camera_lock'):
        if before[k]!=after[k]:reasons.append(k+' changed')
    if before['stride']!=after['stride']:reasons.append('sampling changed')
    if before['mean_loss']-after['mean_loss']<p['min_improvement']:reasons.append('insufficient mean improvement')
    if before['psnr']-after['psnr']>.15:reasons.append('PSNR regression >0.15dB')
    if before['ssim']-after['ssim']>.003:reasons.append('SSIM regression >0.003')
    for k,(a,b) in enumerate(zip(before['mask_iou'],after['mask_iou'])):
        if a-b>p['max_class_iou_regression']:reasons.append(f'class{k} IoU regression')
    a={e['episode']:e for e in before['episodes']};b={e['episode']:e for e in after['episodes']}
    if set(a)!=set(b):reasons.append('episode coverage changed')
    for eid in a.keys()&b.keys():
        x,y=a[eid],b[eid]
        if x['frames']!=y['frames'] or x['mask_coverage']!=y['mask_coverage']:reasons.append(f'coverage changed ep{eid}')
        if y['mean_loss']-x['mean_loss']>p['max_episode_regression']:reasons.append(f'episode regression ep{eid}')
        if y['worst_window']['loss']-x['worst_window']['loss']>p['max_worst_window_regression']:reasons.append(f'worst window regression ep{eid}')
        physics=y['physics']
        if physics['warnings'] or physics['force_limit_violations']:reasons.append(f'physics warning/force ep{eid}')
        if physics['max_contact_penetration_m']>max(.002,x['physics']['max_contact_penetration_m'])+.002:reasons.append(f'penetration regression ep{eid}')
    return dict(passed=not reasons,reasons=reasons,mean_improvement=before['mean_loss']-after['mean_loss'],
                scope='sparse screening, cannot promote' if probe else 'all21 episodes, every source frame, all3 views')


def diagnosis(report,folder):
    worst=max(report['episodes'],key=lambda e:e['worst_window']['loss'])
    features=[]
    for e in report['episodes']:
        features.append([e['mean_loss'],*e['mask_iou'],e['psnr']/30,e['ssim']])
    f=np.array(features);distance=np.linalg.norm((f[:,None]-f[None,:])/np.maximum(f.std(axis=0),.01),axis=-1)
    medoid=report['episodes'][int(np.argmin(distance.sum(axis=1)))]
    residual=[]
    for e in report['episodes']:
        with np.load(folder/f"episode_{e['episode']:06d}/metrics.npz") as z:residual.append(z['centroid_residual'][:,0])
    mean=np.nanmedian(np.concatenate(residual),axis=0)
    return dict(worst_episode=worst['episode'],worst_window=worst['worst_window'],medoid_episode=medoid['episode'],
                front_median_sim_minus_real_centroid_px=mean.tolist(),class_iou=report['mask_iou'],
                interpretation='Persistent label displacement suggests band local height/extent; color residual suggests material/light. Dynamic contact residual may suggest tube friction/mass/radius. Robot and camera edits forbidden.')


def proposals(stage,params,diag):
    choices=[]
    def add(key,values,reason):
        for value in values:
            if abs(value-params[key])<1e-10:continue
            p=copy.deepcopy(params);p[key]=float(value);choices.append((p,dict(parameter=key,before=params[key],after=float(value),reason=reason)))
    if stage in ('green','blue','pink','fine_labels'):
        colors=('green','blue','pink') if stage=='fine_labels' else (stage,)
        for c in colors:
            k={'pink':0,'green':1,'blue':2}[c];dy=diag['front_median_sim_minus_real_centroid_px'][k][1]
            sign=np.sign(dy)*(1 if c!='blue' else -1) if np.isfinite(dy) else 1
            step=.002 if stage=='fine_labels' else .006
            current=params[c+'_label_z']
            add(c+'_label_z',[np.clip(current+s*step,-.025,.025) for s in (sign,-sign,2*sign)],'Correct median front-view label centroid residual; localZ reversed on inverted blue tube')
            factor=.1 if stage=='fine_labels' else .25
            add(c+'_label_height',[np.clip(params[c+'_label_height']*(1+s*factor),.5,1.6) for s in (-1,1)],'Correct label silhouette extent across fixed views')
    elif stage=='appearance':
        add('ambient_delta',[-.08,.08],'Test scene illumination without changing robot materials')
        add('diffuse_scale',[.85,1.15],'Test headlight diffuse intensity; camera parameters fixed')
        add('wall_scale',[.9,1.1],'Reduce whole-frame photometric wall residual')
        add('table_scale',[.8,1.2],'Reduce tabletop photometric residual')
        for c in ('green','blue','pink'):add(c+'_color_scale',[.85,1.15],'Calibrate label albedo; geometry fixed')
    elif stage=='object_physics_geometry':
        add('pink_friction',[.5,1.1],'Tube-side friction candidate; finger friction and all robot parameters immutable')
        add('pink_mass_scale',[.8,1.2],'Tube mass/inertia uncertainty; preserve COM and robot contract')
        add('pink_radius_scale',[.95,1.05],'Consistent tube visual/contact radial scaling with density-preserving mass and inertia')
        add('green_radius_scale',[.95,1.05],'Cross-view green silhouette width; consistent visual/contact geometry')
    return choices


def search(args):
    run=RUN/'search';run.mkdir(exist_ok=True)
    statepath=run/'state.json'
    if statepath.exists():state=read(statepath)
    else:state=dict(params=DEFAULT,head=str(RUN/'base'),full=str(RUN/'baseline'),probe=str(RUN/'baseline_probe'),completed_stages=[],promotions=[],reviewed=[],seen=[])
    stages=['green','blue','pink','appearance','object_physics_geometry','fine_labels']
    for stage in stages:
        if stage in state['completed_stages']:continue
        full=read(Path(state['full'])/'evaluation.json');probe=read(Path(state['probe'])/'evaluation.json')
        diag=diagnosis(full,Path(state['full']));write(run/f'{stage}_diagnosis.json',diag)
        candidates=proposals(stage,state['params'],diag);ranked=[]
        for params,reason in candidates:
            key=digest(params)
            if key in state['seen']:continue
            out=make_candidate(params);probeout=out/'probe'
            if (probeout/'evaluation.json').exists():report=read(probeout/'evaluation.json')
            else:report=evaluate(out,probeout,stride=15,workers=args.workers)
            result=gate(probe,report,probe=True)
            record=dict(stage=stage,candidate=key,proposal=reason,probe=result,mean_loss=report['mean_loss'],status='awaiting_full_gate' if result['passed'] else 'probe_rejected')
            write(out/'review.json',record);state['seen'].append(key)
            if result['passed']:ranked.append((report['mean_loss'],out,params,record))
            else:state['reviewed'].append(record)
            write(statepath,state)
            print('PROBE',stage,key[:8],record['status'],result,flush=True)
        ranked.sort(key=lambda x:x[0]);accepted=False
        for _,out,params,record in ranked:
            if accepted:
                record['status']='superseded_by_better_same_stage_candidate';state['reviewed'].append(record);write(out/'review.json',record);continue
            fullout=out/'full'
            report=read(fullout/'evaluation.json') if (fullout/'evaluation.json').exists() else evaluate(out,fullout,workers=args.workers)
            result=gate(full,report);record['full_gate']=result
            if result['passed']:
                record['status']='promoted';state['params']=params;state['head']=str(out);state['full']=str(fullout);state['probe']=str(out/'probe')
                state['promotions'].append(record);accepted=True
            else:record['status']='full_gate_rejected'
            write(out/'review.json',record);state['reviewed'].append(record);write(statepath,state)
            print('GATE',stage,record['status'],result,flush=True)
        state['completed_stages'].append(stage);write(statepath,state)
    state['status']='complete_bounded_search_all_proposed_candidates_dispositioned'
    state['limitation']='Finite predeclared neighborhood, no global optimum claim; all21 episodes are development data, no held-out generalization claim.'
    write(statepath,state);write(RUN/'accepted.json',state)
    print('SEARCH_COMPLETE',json.dumps(dict(head=state['head'],promotions=len(state['promotions']),reviewed=len(state['reviewed']),params=state['params'])),flush=True)


def finalize(args):
    """Close every pending full gate, then exhaust the declared fine-label neighborhood."""
    statepath=RUN/'search/state.json';state=read(statepath)
    assert len(state['completed_stages'])>=6
    # Earlier screening selected the best candidate per stage. Complete the
    # full gate for every other screen survivor against its actual parent.
    parent=read(RUN/'baseline/evaluation.json')
    for stage in state['completed_stages']:
        for record in state['reviewed']:
            if record['stage']!=stage or record['status']!='superseded_by_better_same_stage_candidate':continue
            out=RUN/'candidates'/record['candidate'];folder=out/'full'
            report=read(folder/'evaluation.json') if (folder/'evaluation.json').exists() else evaluate(out,folder,workers=args.workers)
            result=gate(parent,report);record['full_gate']=result
            record['status']='full_gate_passed_not_selected' if result['passed'] else 'full_gate_rejected'
            write(out/'review.json',record);write(statepath,state)
            print('CLOSED_GATE',stage,record['candidate'][:8],record['status'],flush=True)
        promoted=[r for r in state['promotions'] if r['stage']==stage]
        if promoted:parent=read(RUN/'candidates'/promoted[-1]['candidate']/'full/evaluation.json')
    # Continue only while the fine-label stage found a usable promotion.
    continue_fine=bool([r for r in state['promotions'] if r['stage']=='fine_labels'])
    for iteration in range(1,17):
        if not continue_fine:break
        stage=f'fine_neighborhood_{iteration:02d}'
        if stage in state['completed_stages']:
            continue_fine=bool([r for r in state['promotions'] if r['stage']==stage]);continue
        full=read(Path(state['full'])/'evaluation.json');probe=read(Path(state['probe'])/'evaluation.json')
        diag=diagnosis(full,Path(state['full']));write(RUN/'search'/f'{stage}_diagnosis.json',diag)
        survivors=[]
        for params,reason in proposals('fine_labels',state['params'],diag):
            key=digest(params)
            if key in state['seen']:continue
            out=make_candidate(params);folder=out/'probe'
            report=read(folder/'evaluation.json') if (folder/'evaluation.json').exists() else evaluate(out,folder,stride=15,workers=args.workers)
            result=gate(probe,report,probe=True)
            record=dict(stage=stage,candidate=key,proposal=reason,probe=result,mean_loss=report['mean_loss'],status='probe_rejected')
            if result['passed']:
                folder=out/'full';report=read(folder/'evaluation.json') if (folder/'evaluation.json').exists() else evaluate(out,folder,workers=args.workers)
                fg=gate(full,report);record['full_gate']=fg
                record['status']='full_gate_passed_not_selected' if fg['passed'] else 'full_gate_rejected'
                if fg['passed']:survivors.append((report['mean_loss'],out,params,record))
            state['seen'].append(key);state['reviewed'].append(record);write(out/'review.json',record);write(statepath,state)
            print('FINE_REVIEW',stage,key[:8],record['status'],flush=True)
        continue_fine=bool(survivors)
        if survivors:
            _,out,params,record=min(survivors,key=lambda x:x[0]);record['status']='promoted'
            state['promotions'].append(record);state.update(params=params,head=str(out),full=str(out/'full'),probe=str(out/'probe'))
            write(out/'review.json',record)
        state['completed_stages'].append(stage);write(statepath,state)
    state['fine_neighborhood_exhausted']=not continue_fine
    state['status']='complete_all_screen_survivors_full_gated'
    assert all(r['status'] in ('probe_rejected','full_gate_rejected','full_gate_passed_not_selected','promoted') for r in state['reviewed'])
    write(statepath,state);write(RUN/'accepted.json',state)
    print('FINALIZED',json.dumps(dict(promotions=len(state['promotions']),reviewed=len(state['reviewed']),fine_exhausted=not continue_fine,params=state['params'])),flush=True)


def status(args):
    state=read(RUN/'search/state.json');final=read(Path(state['full'])/'evaluation.json')
    counts={}
    for r in state['reviewed']:counts[r['status']]=counts.get(r['status'],0)+1
    print(json.dumps(dict(status=state.get('status','running'),completed_stages=state['completed_stages'],
        reviewed=len(state['reviewed']),counts=counts,params=state['params'],
        metrics={k:final[k] for k in ('mean_loss','mask_iou','psnr','ssim')},
        promotions=[dict(stage=r['stage'],**r['proposal'],improvement=r['full_gate']['mean_improvement']) for r in state['promotions']],
        last_review=state['reviewed'][-1] if state['reviewed'] else None,
        fine_neighborhood_exhausted=state.get('fine_neighborhood_exhausted')),ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=6);p.add_argument('--finalize',action='store_true');p.add_argument('--status',action='store_true')
    a=p.parse_args();status(a) if a.status else finalize(a) if a.finalize else search(a)
