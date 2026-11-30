"""Isolated live control-path diagnosis, without policy calls or source edits."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
import types

import numpy as np

AE=Path('/opt/zetta-rsr/code/Agentic-Embodied')
SOURCE=AE/'runs/pi05_multitask_v10_replay7_step1800/pen/pen--episode043/episode_000000'
BASE=Path('/opt/zetta-rsr/code/rax/artifacts/gripper-execution-check-20261120')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--case',required=True)
    parser.add_argument('--gpu',required=True)
    parser.add_argument('--collision',type=int,choices=[0,1],required=True)
    parser.add_argument('--position-only',action='store_true')
    parser.add_argument('--asset',help='Diagnostic-only collision overlay override')
    args=parser.parse_args()
    root=BASE/args.case;root.mkdir(parents=True,exist_ok=True)
    for key,folder in [('HOME','home'),('XDG_CACHE_HOME','cache'),('XDG_DATA_HOME','data'),('XDG_CONFIG_HOME','config'),('TMPDIR','tmp')]:
        path=root/folder;path.mkdir(exist_ok=True);os.environ[key]=str(path)
    os.environ['ARX_ISAAC_GPU']=args.gpu
    os.environ['OMNI_KIT_ACCEPT_EULA']='Y';os.environ['ISAACSIM_ACCEPT_EULA']='Y'
    sys.path.insert(0,str(AE))
    from export.session import ManipulationSession
    result={'case':args.case,'collision':bool(args.collision),'position_only':args.position_only,'rows':[]}
    source_hash=hashlib.sha256((SOURCE/'scene.usd').read_bytes()).hexdigest()
    session=ManipulationSession(SOURCE,robot_self_collision=bool(args.collision))
    if args.asset:session.collision_geometry_asset=args.asset
    if args.position_only:
        def position_only(self,native):
            from isaacsim.core.utils.types import ArticulationAction
            self._sync_auxiliary_locks()
            self._last_native_target=np.asarray(native).copy()
            self.robot.apply_action(ArticulationAction(joint_positions=np.asarray(native)))
        session._set_targets=types.MethodType(position_only,session)
    try:
        session.start()
        controller=session.robot.get_articulation_controller()
        names=list(session.dof_names)
        channels=[6,13]
        ids=[i for channel in channels for i in session.joint_indices[channel]]
        def record(label):
            measured=np.asarray(session.robot.get_joint_positions())
            applied=session.robot.get_applied_action()
            row={'label':label,'step':session._steps,'time':float(session.world.current_time),
                 'finger_joint_names':[names[i] for i in ids],
                 'measured_native':measured[ids].tolist(),
                 'requested_native':session._last_native_target[ids].tolist(),
                 'applied_positions':np.asarray(applied.joint_positions)[ids].tolist(),
                 'processed_gripper_commands':session._last_command[[6,13]].tolist()}
            for key,fn in [('max_efforts',controller.get_max_efforts),('joint_efforts',session.robot.get_applied_joint_efforts)]:
                try:row[key]=np.asarray(fn())[ids].tolist()
                except Exception as error:row[key+'_error']=str(error)
            kp,kd=controller.get_gains();row['kp']=np.asarray(kp)[ids].tolist();row['kd']=np.asarray(kd)[ids].tolist()
            row['separations_m']=[float(abs(measured[pair[0]]-measured[pair[1]])) for pair in (session.joint_indices[6],session.joint_indices[13])]
            if args.collision:row['contacts']=session.collision_monitor.snapshot()
            result['rows'].append(row)
            (root/'result.json').write_text(json.dumps(result,indent=2))
            print(json.dumps({k:v for k,v in row.items() if k!='contacts'}),flush=True)
        record('initial')
        from pxr import UsdPhysics
        result['finger_usd']={}
        for name in [names[i] for i in ids]:
            p=session.stage.GetPrimAtPath('/PlacedRobot/Joints/'+name)
            result['finger_usd'][name]={a.GetName():str(a.Get()) for a in p.GetAttributes() if any(t in a.GetName() for t in ('drive:','Limit','jointEnabled'))}
        for channel,opening,label in [(13,0,'right_close'),(6,1,'left_open'),(6,0,'left_close'),(13,1,'right_open')]:
            finger_range=session.mapping.finger_ranges[0 if channel==6 else 1]
            finger=finger_range[0]+opening*(finger_range[1]-finger_range[0])
            target=session._last_command.copy()
            target[channel]=session.mapping.finger_to_hardware_gripper(channel,finger)
            for _ in range(60):session.step(target,observe=False)
            record(label)
        result['status']='completed'
    except Exception:
        result['status']='error';result['error']=traceback.format_exc();print(result['error'],flush=True)
    finally:
        result['source_scene_unchanged']=source_hash==hashlib.sha256((SOURCE/'scene.usd').read_bytes()).hexdigest()
        (root/'result.json').write_text(json.dumps(result,indent=2))
        if session.app:session.app.close()


if __name__=='__main__':main()
