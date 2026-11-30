"""Native relocated rigid-object/fluid room validation; Isaac Sim 5.1 Python."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import numpy as np

def main():
    parser=argparse.ArgumentParser();parser.add_argument('bundle',type=Path);parser.add_argument('output',type=Path);parser.add_argument('--cycle',type=int)
    args=parser.parse_args();root=args.bundle.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(root/'scripts'))
    from validate_room_portable import validate_files
    count=validate_files(root)
    cfg=json.loads((root/'isaacsim.json').read_text());water=bool(cfg.get('particle_fluids'))
    if water and args.cycle is None:
        reports=[]
        for cycle in [1,2]:
            with (out/f'cycle{cycle}.log').open('w') as f:
                result=subprocess.run([sys.executable,'-B',__file__,str(root),str(out),'--cycle',str(cycle)],stdout=f,stderr=subprocess.STDOUT)
            record=out/f'cycle{cycle}.json'
            if not record.exists():raise RuntimeError(f'Fluid cycle {cycle} failed: exit {result.returncode}; see log')
            reports.append(json.loads(record.read_text()))
        passed=all(r['passed'] for r in reports)
        if passed:
            a,b=[r['fluid'] for r in reports]
            passed=a['deliberately_lost_count']<a['initial_count']==b['initial_count'] and b['initial_reset_error_m']<1e-7
        report={'passed':bool(passed),'cycles':reports,'archive_sha256':os.environ.get('PORTABLE_ZIP_SHA256'),'reset_method':'two fresh SimulationApp/GPU solver processes; delete half population after cycle1, recover full population cycle2','learned_policy_tested':False}
        (out/'native_relocation.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({'passed':passed,'report':str(out/'native_relocation.json')},indent=2),flush=True)
        if not passed:raise SystemExit(1)
        return
    os.environ['OMNI_KIT_ACCEPT_EULA']='Y';os.environ['WARP_CACHE_PATH']=str(out/'warp')
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'width':640,'height':480,'active_gpu':0,'physics_gpu':0,'multi_gpu':False,'renderer':'RayTracedLighting','anti_aliasing':0})
    report={'passed':False,'hashed_files':count,'errors':[],'learned_policy_tested':False,'archive_sha256':os.environ.get('PORTABLE_ZIP_SHA256')}
    try:
        import carb,cv2,omni.usd
        from pxr import Usd,UsdGeom,UsdPhysics,UsdUtils,PhysxSchema,PhysicsSchemaTools
        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleArticulation,SingleRigidPrim
        from isaacsim.core.utils.types import ArticulationAction
        from isaacsim.sensors.camera import Camera
        from omni.physx import get_physx_simulation_interface
        from package_room_tasks import geometry
        if water:
            sys.path.insert(0,str(root/'runtime/source'))
            from modeling_agent.isaac_replay.trajectory import warp_maps as fluid_warp
            cal=json.loads((root/'calibration/lift_camera_baseline_v1.json').read_text())
            warp=lambda name:fluid_warp(cal,name.replace('_rgb',''))
            for setting in ['/physics/updateToUsd','/physics/updateParticlesToUsd','/physics/updateVelocitiesToUsd']:carb.settings.get_settings().set(setting,True)
        else:
            from common import warp_maps
            warp=lambda name:warp_maps(name.replace('_rgb',''))
        carb.settings.get_settings().set('/persistent/app/viewport/displayOptions',0)
        omni.usd.get_context().open_stage(str(root/cfg['stage']))
        stage=omni.usd.get_context().get_stage()
        _,assets,unresolved=UsdUtils.ComputeAllDependencies(str(root/cfg['stage']))
        assert not unresolved and all(Path(p).resolve().is_relative_to(root) for p in assets)
        roles=json.loads((root/'scene_roles.json').read_text())
        assignments=[(r,p) for r,paths in roles['roles'].items() for p in paths]
        for i,(_,path) in enumerate(assignments):
            assert stage.GetPrimAtPath(path),path
            for _,other in assignments[i+1:]:assert not(path==other or path.startswith(other+'/') or other.startswith(path+'/')),(path,other)
        physical_counts={'bodies':0,'joints':0,'colliders':0,'particle_systems':0};scenes=[]
        for p in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()):
            path=str(p.GetPath());owners=[r for r,q in assignments if path==q or path.startswith(q+'/')]
            physical=p.HasAPI(UsdPhysics.RigidBodyAPI) or p.HasAPI(UsdPhysics.CollisionAPI) or p.HasAPI(UsdPhysics.ArticulationRootAPI) or p.IsA(UsdPhysics.Joint) or p.IsA(PhysxSchema.PhysxParticleSystem) or p.HasAPI(PhysxSchema.PhysxParticleSetAPI)
            if physical:assert len(owners)==1 and owners[0] in ['robot','task','supports'],(path,owners)
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                assert UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get(),path
                assert not UsdPhysics.RigidBodyAPI(p).GetKinematicEnabledAttr().Get(),path
                physical_counts['bodies']+=1
            if p.HasAPI(UsdPhysics.CollisionAPI):
                assert UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get(),path
                physical_counts['colliders']+=1
            if p.IsA(UsdPhysics.Joint):
                assert UsdPhysics.Joint(p).GetJointEnabledAttr().Get(),path
                physical_counts['joints']+=1
            if p.IsA(PhysxSchema.PhysxParticleSystem):physical_counts['particle_systems']+=1
            if p.IsA(UsdPhysics.Scene):scenes.append(path)
        assert scenes==['/PhysicsScene'] and not stage.GetPrimAtPath('/PlacedRobot/Bodies/table')
        adaptation=json.loads((root/'scene_adaptation.json').read_text())
        for name in adaptation['removed_chairs']:assert not stage.GetPrimAtPath('/Room/Room/'+name)
        floor_z=geometry(stage.GetPrimAtPath('/Supports/Floor'))[:,2].max();table_z=geometry(stage.GetPrimAtPath('/Supports/Table'))[:,2].max()
        gaps=[float(geometry(stage.GetPrimAtPath('/PlacedRobot/Bodies/wheel_'+str(i)))[:,2].min()-floor_z) for i in [1,2,3]]
        obj_gaps={n:float(geometry(stage.GetPrimAtPath(cfg['target_prims'][n]),True)[:,2].min()-table_z) for n in cfg['initial_object_poses']}
        assert max(abs(x) for x in [*gaps,*obj_gaps.values()])<1e-6
        report.update(initial_geometry={'wheel_floor_gaps_m':gaps,'object_table_gaps_m':obj_gaps,'table_z_m':float(table_z)},physical_ownership=physical_counts,background_physics_absent=True,dependency_closure_local=True,lift_adaptation=cfg['lift_adaptation'])
        world=World(physics_dt=cfg['physics_dt'],rendering_dt=cfg['rendering_dt'],stage_units_in_meters=1.,backend='numpy',device='cpu',physics_prim_path='/PhysicsScene')
        if water:
            world.get_physics_context().enable_gpu_dynamics(True);world.get_physics_context().set_broadphase_type('GPU')
        robot=world.scene.add(SingleArticulation(prim_path=cfg['articulation_prim'],name='robot'))
        objects={n:world.scene.add(SingleRigidPrim(prim_path=cfg['target_prims'][n],name=n)) for n in cfg['initial_object_poses']}
        world.reset()
        q=np.array([cfg['initial_joint_positions'][n] for n in robot.dof_names]);effort=np.zeros_like(q)
        for name,hold in cfg.get('auxiliary_joint_hold',{}).items():effort[robot.dof_names.index(name)]=hold['effort_N']
        data=np.load(root/'reset_state.npz',allow_pickle=False)
        assert all(abs(cfg['initial_joint_positions'][n]-v)<1e-10 for n,v in zip(data['robot_joint_names'],data['robot_joint_positions']))
        for i,n in enumerate(data['object_ids']):
            assert np.allclose(data['object_positions_m'][i],cfg['initial_object_poses'][str(n)]['position_m'],atol=1e-10)
        lift_delta=cfg['lift_adaptation'];assert abs(lift_delta['delta_m']-.4)<1e-10 and abs(cfg['initial_joint_positions']['joint_lift']-lift_delta['source_position_m']-.4)<1e-10
        def reset():
            rp=cfg['initial_robot_pose'];robot.set_world_pose(np.array(rp['position_m']),np.array(rp['quaternion_wxyz']))
            robot.set_joint_positions(q);robot.set_joint_velocities(np.zeros_like(q));robot.apply_action(ArticulationAction(joint_positions=q,joint_velocities=np.zeros_like(q)));robot.set_joint_efforts(effort)
            for n,o in objects.items():
                p=cfg['initial_object_poses'][n];o.set_world_pose(np.array(p['position_m']),np.array(p['quaternion_wxyz']));o.set_linear_velocity(np.zeros(3));o.set_angular_velocity(np.zeros(3))
            world.physics_sim_view.update_articulations_kinematic()
        def errors():
            e={'robot_joints':float(np.max(abs(robot.get_joint_positions()-q))),'robot_position_m':float(np.linalg.norm(robot.get_world_pose()[0]-cfg['initial_robot_pose']['position_m']))}
            for n,o in objects.items():
                pp,qq=o.get_world_pose();p=cfg['initial_object_poses'][n];qt=np.array(p['quaternion_wxyz'])
                e[n+'_position_m']=float(np.linalg.norm(pp-p['position_m']));e[n+'_quaternion']=float(min(np.linalg.norm(qq-qt),np.linalg.norm(qq+qt)))
                e[n+'_velocity']=float(max(np.linalg.norm(o.get_linear_velocity()),np.linalg.norm(o.get_angular_velocity())))
            return e
        reset();report['first_reset']=errors();report['dof_names']=robot.dof_names
        if water:
            entry=cfg['particle_fluids'][0];prim=stage.GetPrimAtPath(entry['particles_prim']);particles=UsdGeom.PointInstancer(prim)
            fluid=np.load(root/entry['reset_file'],allow_pickle=False);pos=fluid['positions'];vel=fluid['velocities']
            assert np.isfinite(pos).all() and pos.shape==vel.shape and len(pos)>0
            assert stage.GetPrimAtPath(entry['system_prim']).IsA(PhysxSchema.PhysxParticleSystem)
            assert PhysxSchema.PhysxParticleSetAPI(prim).GetFluidAttr().Get()
            assert str(PhysxSchema.PhysxParticleAPI(prim).GetParticleSystemRel().GetTargets()[0])==entry['system_prim']
            particles.GetPositionsAttr().Set(pos.tolist());particles.GetVelocitiesAttr().Set(vel.tolist());particles.GetProtoIndicesAttr().Set([0]*len(pos))
            report['fluid']={'initial_count':len(pos),'initial_reset_error_m':float(np.max(abs(np.asarray(particles.GetPositionsAttr().Get())-pos))),'binding_valid':True}
        else:
            from runtime import observation,action_to_joints
            values=dict(zip(robot.dof_names,robot.get_joint_positions()));state=observation(values)
            expected=json.loads((root/'task.yaml').read_text())['start_state']
            report['state_error']=float(np.max(abs(state-expected)))
            _,residual=action_to_joints(state[:16],values);report['identity_action_ik_residual']=residual
            assert len(state)==17 and len(cfg['mapped_dofs'])==16 and report['state_error']<1e-5 and max(residual)<1e-5
        cameras={n:Camera(prim_path=p,resolution=(640,480)) for n,p in cfg['camera_prims'].items()}
        cameras['placement_review']=Camera(prim_path=cfg['side_camera_prim'],resolution=(640,360))
        for c in cameras.values():c.initialize()
        report['cameras']={}
        for n,c in cameras.items():
            raw=None
            for _ in range(45):
                world.render();a=c.get_rgba()
                if a is not None and np.asarray(a).size:raw=np.asarray(a)
            assert raw is not None and raw.ndim==3 and raw.shape[2]==4,n
            image=raw[:,:,:3].astype('uint8')
            if n!='placement_review':image=cv2.remap(image,*warp(n),cv2.INTER_LINEAR)
            filename=(f'cycle{args.cycle}_' if args.cycle else '')+n+'.png'
            cv2.imwrite(str(out/filename),cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
            if args.cycle in [None,1]:cv2.imwrite(str(out/(n+'.png')),cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
            report['cameras'][n]={'file':filename,'shape':list(image.shape),'std':float(image.std()),'mean':float(image.mean()),'calibrated_warp':n!='placement_review'}
            assert image.std()>2,n
        contacts=set();drift={n:0. for n in objects};qdrift=0.;joint_drift=np.zeros_like(q);steps=round(1/cfg['physics_dt'])
        lift_body=SingleRigidPrim(prim_path='/PlacedRobot/Bodies/lift_1',name='lift_measurement');lift_body.initialize()
        lift_initial=lift_body.get_world_pose()[0].copy()
        for i in range(steps):
            robot.set_joint_efforts(effort);world.step(render=False)
            qq=robot.get_joint_positions();assert np.isfinite(qq).all();qdrift=max(qdrift,float(np.max(abs(qq-q))));joint_drift=np.maximum(joint_drift,abs(qq-q))
            for n,o in objects.items():
                pp,oq=o.get_world_pose();assert np.isfinite(pp).all() and np.isfinite(oq).all()
                drift[n]=max(drift[n],float(np.linalg.norm(pp-cfg['initial_object_poses'][n]['position_m'])))
            if water:
                pp=np.asarray(particles.GetPositionsAttr().Get());vv=np.asarray(particles.GetVelocitiesAttr().Get())
                assert pp.shape==pos.shape and vv.shape==vel.shape and np.isfinite(pp).all() and np.isfinite(vv).all()
            headers,_=get_physx_simulation_interface().get_contact_report()
            for h in headers:contacts.add(tuple(sorted(str(PhysicsSchemaTools.intToSdfPath(getattr(h,'collider'+str(k)))) for k in [0,1])))
        contact_objects={n:any(any('/Supports/Table' in p for p in pair) and any(cfg['target_prims'][n]+'/' in p for p in pair) for pair in contacts) for n in objects}
        limits=adaptation['validation_tolerances']
        joint_limits=np.array([limits['linear_joint_drift_m'] if ('catch' in n or n=='joint_lift' or n in ['left_joint7','left_joint8','right_joint17','right_joint18']) else limits['angular_joint_drift_rad'] for n in robot.dof_names])
        lift_drift=float(np.linalg.norm(lift_body.get_world_pose()[0]-lift_initial))
        report['static_hold']={'steps':steps,'duration_s':steps*cfg['physics_dt'],'max_object_root_drift_m':drift,'max_robot_joint_drift':qdrift,'joint_drift_by_name':dict(zip(robot.dof_names,map(float,joint_drift))),'lift_body_position_drift_m':lift_drift,'object_table_contacts':contact_objects,'contact_pairs':[list(p) for p in sorted(contacts)],'tolerances':limits}
        if water:
            fluid_end=np.asarray(particles.GetPositionsAttr().Get())
            report['fluid'].update(final_count=len(fluid_end),finite=True,maximum_solver_displacement_m=float(np.max(np.linalg.norm(fluid_end-pos,axis=1))),
                count_below_table=int(np.count_nonzero(fluid_end[:,2]<table_z-.005)),final_bounds_m=[fluid_end.min(0).tolist(),fluid_end.max(0).tolist()],
                displacement_percentiles_m=np.percentile(np.linalg.norm(fluid_end-pos,axis=1),[50,95,99,100]).tolist())
        assert max(drift.values())<limits['object_root_drift_m'] and np.all(joint_drift<joint_limits) and lift_drift<.005 and all(contact_objects.values()),report['static_hold']
        if water:
            report['fluid'].update(final_count=len(pp),finite=True,maximum_solver_displacement_m=float(np.max(np.linalg.norm(np.asarray(particles.GetPositionsAttr().Get())-pos,axis=1))))
            world.stop();lost=len(pos)
            if args.cycle==1:
                lost=len(pos)//2;particles.GetPositionsAttr().Set(pos[:lost].tolist());particles.GetVelocitiesAttr().Set(vel[:lost].tolist());particles.GetProtoIndicesAttr().Set([0]*lost)
            report['fluid']['deliberately_lost_count']=lost
        else:
            n=next(iter(objects));p=cfg['initial_object_poses'][n];objects[n].set_world_pose(np.array(p['position_m'])+[0,0,.05],np.array(p['quaternion_wxyz']))
            world.reset();reset();report['repeat_reset']=errors();assert max(report['repeat_reset'].values())<1e-5
        assert max(report['first_reset'].values())<1e-5
        import isaacsim
        report['runtime']={'isaacsim':(Path(isaacsim.__file__).parent/'VERSION').read_text().strip(),'renderer':'RayTracedLighting','physics':'native GPU PhysX particles' if water else 'native CPU PhysX','gpus':subprocess.check_output(['nvidia-smi','--query-gpu=index,name,driver_version','--format=csv,noheader'],text=True).strip().splitlines()}
        report['passed']=True
    except Exception as exc:
        report['errors'].append(str(exc));report['traceback']=traceback.format_exc();traceback.print_exc()
    path=out/(f'cycle{args.cycle}.json' if args.cycle else 'native_relocation.json')
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(report,indent=2),flush=True)
    app.close()
    if not report['passed']:raise SystemExit(1)

if __name__=='__main__':main()
