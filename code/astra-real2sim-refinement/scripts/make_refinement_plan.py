"""Concrete bounded numerical probes proposed by the supervising session."""
import argparse,copy,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from modeling_agent.refinement.scene import digest
from modeling_agent.refinement.lighting import source_lighting
from modeling_agent.refinement.camera import source_camera

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--family',choices=['lighting','materials','camera','physics','geometry','initialization','label','coupled_camera'],required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--step-scale',type=float,default=1.);a=p.parse_args()
    control=a.run/'proposal_control.json'
    if control.exists() and json.loads(control.read_text()).get('pause_at_next_generation'):
        print('SUPERVISOR_BOUNDARY_PAUSE',control,flush=True);raise SystemExit(75)
    state=json.loads((a.run/'state.json').read_text());scene=json.loads((a.run/'revisions'/state['accepted_revision']/'scene.json').read_text());links={l['id']:l for l in scene['links']};cases=[];step=a.step_scale
    rationale={'coupled_camera':'Consecutive accepted left-camera translation/FOV gates expose parameter coupling. Test a bounded shared joint direction at progressively smaller steps; no change to physical trajectories.', 'lighting':'Dark table, bright wall and directional highlights disagree across views; probe shared illumination without changing masks or trajectories.','materials':'Observed colored surface intensity, robot shell and background differ; probe material edits separately from lighting, with all poses unchanged.','camera':'Worst windows show persistent image displacement around gripper and rack; probe shared extrinsics and field of view across every rollout.','physics':'Frequent failure to lift tube suggests gripper closing calibration, friction, mass or contact compliance; replay actions for every candidate.','geometry':'Tube width, height and rack support/hole geometry can change both silhouette and grasp contacts; jointly update collision/visual scale with consistent inertia.','label':'Across-view label alignment suggests a remaining shared painted-band height/position mismatch; test local mesh refinement without changing collision geometry.','initialization':'First frames show upright target tubes; existing relative-box initializer can introduce tilt. Test shared reset-only corrections; no future object poses drive simulation.'}[a.family]
    def add(name,target,changes,section=None,mode='physics'):
        op={'target':target,'changes':changes}
        if section:op['section']=section
        cases.append({'id':name,'mode':mode,'operations':[op]})
    if a.family=='lighting':
        d=copy.deepcopy(scene.get('lighting') or source_lighting(scene))
        for field,width in [('ambient_rgb',.1),('headlight_diffuse_rgb',.15),('key_diffuse_rgb',.2)]:
            for sign in [-1,1]:
                val=np.clip(np.array(d[field])+sign*width*step,0,1.5).tolist();add(field+('_less' if sign<0 else '_more'),'lighting',{field:val},mode='fixed_state_photometric')
        for label,pos in [('left',[-.4,.4,1.6]),('right',[.8,.4,1.6]),('front',[.4,-.4,1.6]),('back',[.4,.8,1.6]),('higher',[*d['key_position'][:2],2.3]),('lower',[*d['key_position'][:2],1.0])]:add('key_'+label,'lighting',{'key_position':pos},mode='fixed_state_photometric')
        direction=(np.array([.5,.25,0])-d['key_position']).tolist();add('key_aim_table','lighting',{'key_direction':direction},mode='fixed_state_photometric')
        for label,offset in [('warm',[.04,0,-.04]),('cool',[-.04,0,.04])]:add(label+'_ambient','lighting',{'ambient_rgb':np.clip(np.array(d['ambient_rgb'])+np.array(offset)*step,0,1.5).tolist()},mode='fixed_state_photometric')
        add('toggle_shadow','lighting',{'key_castshadow':not d['key_castshadow']},mode='fixed_state_photometric')
    elif a.family=='materials':
        groups={'rack':['yellow_test_tube_rack'],'wall':['white_laboratory_wall'],'table':['black_laboratory_table'],'robot_right':[n for n in links if n.startswith('right_')],'robot_left':[n for n in links if n.startswith('left_')],'label':['pink_labelled_target_tube']}
        for group,names in groups.items():
            for sign in [-1,1]:
                ops=[]
                for name in names:
                    parts=copy.deepcopy(links[name]['texture']['parts'])
                    for part in parts:
                        if group=='label' and 'band' not in part['geom']:continue
                        part['rgba'][:3]=np.clip(np.array(part['rgba'][:3])*(1+sign*.25*step),0,1).tolist()
                    ops.append({'target':name,'section':'texture','changes':{'parts':parts}})
                cases.append({'id':group+('_dark' if sign<0 else '_bright'),'mode':'fixed_state_photometric','operations':ops})
        for label,alpha in [('transparent',.06),('opaque',.4)]:
            ops=[]
            for name,l in links.items():
                if not any('glass' in p['geom'] or p['rgba'][3]<.5 for p in l['texture']['parts']):continue
                parts=copy.deepcopy(l['texture']['parts'])
                for part in parts:
                    if part['rgba'][3]<.5:part['rgba'][3]=alpha
                ops.append({'target':name,'section':'texture','changes':{'parts':parts}})
            if ops:cases.append({'id':'glass_'+label,'mode':'fixed_state_photometric','operations':ops})
    elif a.family=='camera':
        cameras={name:source_camera(scene,name) for name in ["right_cam","front_cam","left_cam"]};cameras.update(scene.get('cameras',{}))
        for name in ['right_cam','front_cam','left_cam']:
            d=cameras[name]
            for sign in [-1,1]:add(name+('_wide' if sign>0 else '_narrow'),'camera:'+name,{'fovy':d['fovy']+sign*3*step},mode='fixed_state_photometric')
            for axis in range(3):
                for sign in [-1,1]:
                    pos=np.array(d['position']);pos[axis]+=sign*.01*step;add(f'{name}_pos_{axis}_{sign+1}','camera:'+name,{'position':pos.tolist()},mode='fixed_state_photometric')
                    rot=Rotation.from_quat(d['quaternion_wxyz'],scalar_first=True)*Rotation.from_rotvec(np.eye(3)[axis]*np.deg2rad(sign*3*step));add(f'{name}_rot_{axis}_{sign+1}','camera:'+name,{'quaternion_wxyz':rot.as_quat(scalar_first=True).tolist()},mode='fixed_state_photometric')
    elif a.family=='coupled_camera':
        d=scene.get('cameras',{}).get('left_cam') or source_camera(scene,'left_cam')
        for sign in [-1,1]:
            for fov_sign in [-1,1]:
                pos=list(d['position']);pos[1]+=sign*.005*step
                name='left_y_'+('increase' if sign>0 else 'decrease')+'_fov_'+('increase' if fov_sign>0 else 'decrease')
                add(name,'camera:left_cam',{'position':pos,'fovy':d['fovy']+fov_sign*1.5*step},mode='fixed_state_photometric')
    elif a.family=='label':
        import struct
        link=links['pink_labelled_target_tube'];name='pink_external_band';override=link['geo']['mesh_overrides'].get(name)
        path=Path(override['path']) if override else Path(scene['seed_dir'])/'meshes'/f'{name}.stl'
        raw=path.read_bytes();n=struct.unpack_from('<I',raw,80)[0];dtype=np.dtype([('normal','<f4',(3,)),('vertices','<f4',(3,3)),('attribute','<u2')]);tri=np.frombuffer(raw,offset=84,count=n,dtype=dtype);z=tri['vertices'][:,:,2];center=float((z.min()+z.max())/2);height=float(z.max()-z.min())
        folder=Path('assets/pickup_label_refinements').resolve();folder.mkdir(exist_ok=True)
        from modeling_agent.refinement.scene import sha_file
        for kind in ['height','position']:
            for sign in [-1,1]:
                nc=center+(sign*.005*step if kind=='position' else 0);nh=height*(1+sign*.2*step if kind=='height' else 1)
                if not (.10<=nc<=.18 and .010<=nh<=.035):continue
                d=tri.copy();d['vertices'][:,:,2]=nc+(z-center)*nh/height;data=raw[:84]+d.tobytes()
                import hashlib
                dest=folder/('label_'+hashlib.sha256(data).hexdigest()[:20]+'.stl')
                if dest.exists():assert dest.read_bytes()==data
                else:dest.write_bytes(data)
                overrides=copy.deepcopy(link['geo']['mesh_overrides']);overrides[name]={'path':str(dest),'sha256':sha_file(dest)}
                add(kind+('_lower' if sign<0 else '_higher'),link['id'],{'mesh_overrides':overrides},'geo',mode='fixed_state_photometric')
    elif a.family=='physics':
        c=scene['controller']
        for field,width,lo,hi in [('finger_closed_m',.0025,0,.03),('force_scale',.125,.125,1),('gripper_encoder_closed',.15,-1.4,-.5)]:
            for sign in [-1,1]:add(field+('_less' if sign<0 else '_more'),'controller',{field:float(np.clip(c[field]+sign*width*step,lo,hi))})
        for mult in [.5,2.]:add('mass_'+str(mult).replace('.','_'),'pink_labelled_target_tube',{'mass_kg':float(np.clip(links['pink_labelled_target_tube']['physics']['mass_kg']*mult,.005,.08))},'physics')
        for group,names in [('tube',['pink_labelled_target_tube']),('rack',['yellow_test_tube_rack']),('fingers',['right_link7','right_link8'])]:
            for value in [.3,1.2]:cases.append({'id':group+'_friction_'+str(value).replace('.','_'),'mode':'physics','operations':[{'target':n,'section':'physics','changes':{'friction':[value,.0001,.00001]}} for n in names]})
        for tau in [.005,.04]:add('tube_compliance_'+str(tau).replace('.','_'),'pink_labelled_target_tube',{'solref':[tau,1.]},'physics')
        add('solver_finer','solver',{'timestep':1/1920});add('solver_iterations','solver',{'iterations':200})
    elif a.family=='geometry':
        for name in ['pink_labelled_target_tube','yellow_test_tube_rack']:
            for axis in ['all',0,1,2]:
                for sign in [-1,1]:
                    scale=np.array(links[name]['geo']['scale']);scale*=1+sign*.04*step if axis=='all' else 1
                    if axis!='all':scale[axis]*=1+sign*.04*step
                    if np.any(scale<.8) or np.any(scale>1.2):continue
                    add(name+f'_{axis}_{sign+1}',name,{'scale':scale.tolist()},'geo')
    else:
        d=scene.get('initialization_model',{});add('toggle_upright','initialization_model',{'upright_target':not d.get('upright_target',False)})
        for axis in range(2):
            for sign in [-1,1]:
                xy=np.array(d.get('target_xy_offset',[0.,0.]));xy[axis]+=sign*.01*step
                if max(abs(xy))<=.03:add(f'target_xy_{axis}_{sign+1}','initialization_model',{'target_xy_offset':xy.tolist()})
        for sign in [-1,1]:
            z=d.get('target_z_offset',0)+sign*.003*step
            if abs(z)<=.01:add('target_z_'+str(sign+1),'initialization_model',{'target_z_offset':z})
    from modeling_agent.refinement.scene import apply_patch
    valid=[];excluded=[];seen=set()
    for case in cases:
        try:revision=digest(apply_patch(scene,{'base_revision':digest(scene),'rationale':rationale,'operations':case['operations']}))
        except ValueError as e:excluded.append({'id':case['id'],'reason':str(e)});continue
        if revision==digest(scene) or revision in seen:excluded.append({'id':case['id'],'reason':'duplicate or no-op'});continue
        seen.add(revision);valid.append(case)
    a.output.write_text(json.dumps({'base_revision':digest(scene),'family':a.family,'step_scale':step,'rationale':rationale,'cases':valid,'excluded':excluded},indent=2));print('PLAN',a.family,len(valid),'cases')
if __name__=='__main__':main()
