#!/usr/bin/env python3
"""Clone a prepared LIFT Pi0.5 scene with cm lift/x offsets."""
import argparse, json, shutil, subprocess, xml.etree.ElementTree as ET
from pathlib import Path

def main():
    p=argparse.ArgumentParser(); p.add_argument('--base',type=Path,required=True); p.add_argument('--output-root',type=Path,required=True); p.add_argument('--alignment',type=Path,default=Path('pi05-simulation-alignment.zip')); p.add_argument('--isaac-python',required=True); p.add_argument('--mujoco-python',required=True); p.add_argument('--lift-cm',type=int); p.add_argument('--x-cm',type=int)
    a=p.parse_args(); base=a.base.resolve(); outroot=a.output_root.resolve(); outroot.mkdir(parents=True,exist_ok=True)
    variants=[(a.lift_cm,a.x_cm)] if a.lift_cm is not None else [(z,x) for z in (3,6,9) for x in (-3,3,6)]
    for lift_cm,x_cm in variants:
        name=f'lift{lift_cm:+03d}_x{x_cm:+03d}'.replace('+','p').replace('-','m')
        root=outroot/name; bundle=root/'episode_000000'; root.mkdir(parents=True,exist_ok=False); shutil.copytree(base, bundle)
        # remove inherited rollout/private material if the source root is a run root
        for extra in ('rollout_001','trial.json','runtime_limits.json'):
            q=root/extra
            if q.is_dir(): shutil.rmtree(q)
            elif q.exists(): q.unlink()
        xml=bundle/'scene.xml'; tree=ET.parse(xml); r=tree.getroot(); wb=r.find('worldbody'); robot=next(b for b in wb if b.get('name')=='base_link'); robot.set('pos',f'{x_cm/100:.9f} 0 0')
        lift=next(b for b in robot.iter('body') if b.get('name')=='lift_1'); pos=[float(v) for v in lift.get('pos').split()]; pos[2]+=lift_cm/100; lift.set('pos',' '.join(f'{v:.12g}' for v in pos)); tree.write(xml)
        # Recompile MuJoCo model and reset state from the unchanged keyframe.
        code='import mujoco, numpy as np; m=mujoco.MjModel.from_xml_path(r); mujoco.mj_saveModel(m,str(mj)); d=mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m,d,0); np.savez(rs,qpos=d.qpos,qvel=d.qvel,time=0.)'
        ns={'r':str(xml),'mj':str(bundle/'model.mjb'),'rs':str(bundle/'reset_state.npz')}; exec(compile(code,'<variant>','exec'),ns)
        subprocess.run([a.mujoco_python,'scripts/deployment/convert_arx_scene_to_isaacsim.py',str(xml),str(bundle),'--mujoco-python',a.mujoco_python,'--isaac-python',a.isaac_python],check=True)
        subprocess.run([a.mujoco_python,'scripts/deployment/prepare_pi05_lift_profile.py','--bundle',str(bundle),'--alignment',str(a.alignment),'--max-joint-step-rad','none'],check=True)
        subprocess.run([a.mujoco_python,'scripts/deployment/validate_pi05_lift_calibration.py','--bundle',str(bundle)],check=True)
        meta={'lift_offset_cm':lift_cm,'x_offset_cm':x_cm,'name':name,'base_scene':str(base)}; (root/'variant.json').write_text(json.dumps(meta,indent=2)+'\n')
        print(root,flush=True)
if __name__=='__main__': main()
