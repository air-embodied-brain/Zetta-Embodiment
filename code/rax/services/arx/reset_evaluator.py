"""World-frame reset targets with explicit object orientation requirements."""
import math
import numpy as np

MODES={'full_orientation','axis_alignment','position_only'}
def _vector(value,n,label):
    a=np.asarray(value,dtype=float)
    if a.shape!=(n,) or not np.isfinite(a).all():raise ValueError('Invalid '+label)
    return a

def validate(target):
    if not isinstance(target,dict) or set(target)-{'objects','robot'} or not isinstance(target.get('objects'),dict) or not target['objects']:
        raise ValueError('Reset target requires nonempty objects')
    for name,v in target['objects'].items():
        allowed={'position_m','quaternion_wxyz','position_tolerance_m','angle_tolerance_rad','orientation_mode','local_axis'}
        if not isinstance(name,str) or not name.startswith('/') or not isinstance(v,dict) or set(v)-allowed:raise ValueError('Invalid reset object target')
        mode=v.get('orientation_mode','full_orientation')
        if mode not in MODES:raise ValueError('Invalid orientation_mode')
        _vector(v.get('position_m'),3,'target position')
        if mode!='position_only' or 'quaternion_wxyz' in v:
            q=_vector(v.get('quaternion_wxyz'),4,'target quaternion')
            if abs(np.linalg.norm(q)-1)>1e-4:raise ValueError('Quaternion must be normalized wxyz')
        keys=['position_tolerance_m']+(['angle_tolerance_rad'] if mode!='position_only' or 'angle_tolerance_rad' in v else [])
        for k in keys:
            x=v.get(k)
            if type(x) not in (int,float) or not math.isfinite(x) or x<=0:raise ValueError('Explicit positive '+k+' required')
        if mode=='axis_alignment':
            axis=_vector(v.get('local_axis'),3,'local_axis')
            if abs(np.linalg.norm(axis)-1)>1e-4:raise ValueError('local_axis must be a unit vector in object coordinates')
        elif 'local_axis' in v:raise ValueError('local_axis is only valid for axis_alignment')
    if 'robot' in target:
        rob=target['robot']
        if not isinstance(rob,dict) or set(rob)!={'joint_positions','joint_tolerance'} or not isinstance(rob['joint_positions'],dict) or not rob['joint_positions']:
            raise ValueError('Robot target requires named joints and positive tolerance')
        t=rob['joint_tolerance']
        if type(t) not in (int,float) or not math.isfinite(t) or t<=0:raise ValueError('Invalid joint tolerance')
        if not all(isinstance(k,str) and type(v) in (int,float) and math.isfinite(v) for k,v in rob['joint_positions'].items()):raise ValueError('Invalid robot joint target')
    return target

def rotate_axis(q,axis):
    q=np.asarray(q,dtype=float);q=q/np.linalg.norm(q);a=np.asarray(axis,dtype=float)
    return a+2*np.cross(q[1:],np.cross(q[1:],a)+q[0]*a)

def compare(target,poses,joints):
    validate(target);checks={}
    for path,g in target['objects'].items():
        mode=g.get('orientation_mode','full_orientation')
        if path not in poses:checks[path]={'matched':False,'reason':'missing measured pose','orientation_mode':mode};continue
        p,q=poses[path];p=np.asarray(p,dtype=float);q=np.asarray(q,dtype=float)
        if p.shape!=(3,) or not np.isfinite(p).all() or (mode!='position_only' and (q.shape!=(4,) or not np.isfinite(q).all() or np.linalg.norm(q)<1e-6)):
            checks[path]={'matched':False,'reason':'invalid measured pose','orientation_mode':mode};continue
        distance=float(np.linalg.norm(p-g['position_m']))
        check=dict(matched=bool(distance<=g['position_tolerance_m']),position_error_m=distance,orientation_mode=mode)
        if mode!='position_only':
            q=q/np.linalg.norm(q);goal=np.asarray(g['quaternion_wxyz'],dtype=float);goal/=np.linalg.norm(goal)
            if mode=='axis_alignment':
                # Directed axis: roll ignored; end-for-end reversal remains an error.
                angle=math.acos(float(np.clip(np.dot(rotate_axis(q,g['local_axis']),rotate_axis(goal,g['local_axis'])),-1,1)))
                check['axis_error_rad']=angle
            else:
                angle=2*math.acos(float(np.clip(abs(np.dot(q,goal)),0,1)))
                check['angle_error_rad']=angle
            check['matched']=bool(check['matched'] and angle<=g['angle_tolerance_rad'])
        checks[path]=check
    for n,v in target.get('robot',{}).get('joint_positions',{}).items():
        checks['joint:'+n]={'matched':bool(n in joints and abs(joints[n]-v)<=target['robot']['joint_tolerance'])}
    success=all(v['matched'] for v in checks.values())
    return dict(evaluator='reset_pose_alignment_v1',success=success,progress=float(sum(v['matched'] for v in checks.values())/len(checks)),checks=checks,admission='requires_env_verification')

def evaluate(s,target):
    # Measurement must not reauthor live USD transforms/contact settings.
    # In particular, wrapping base_link with RigidPrim defaults invalidates
    # the whole articulation's tensor view when collider children are rebuilt.
    from isaacsim.core.prims import RigidPrim
    paths=tuple(p for p in target['objects'] if p != s.config['articulation_prim'])
    cache=getattr(s,'_reset_measurement_view',None)
    if cache is None or cache[0] != paths:
        view=None
        if paths:
            view=RigidPrim(prim_paths_expr=list(paths),name='reset_target_measure',
                           reset_xform_properties=False,prepare_contact_sensors=False)
            view.initialize()
        cache=(paths,view);s._reset_measurement_view=cache
    poses={}
    if cache[1] is not None:
        view=cache[1];p,q=view.get_world_poses()
        poses.update(zip(view.prim_paths,zip(p,q)))
    if s.config['articulation_prim'] in target['objects']:
        poses[s.config['articulation_prim']]=s.robot.get_world_pose()
    return compare(target,poses,dict(zip(s.dof_names,s.robot.get_joint_positions())))
