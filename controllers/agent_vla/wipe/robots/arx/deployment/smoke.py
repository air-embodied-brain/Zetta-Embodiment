"""Simulator-independent deployment-boundary reset/action/reset validation."""
from pathlib import Path
import dataclasses
import json
import numpy as np
from PIL import Image
from robots.arx.gateway.backend import DirectBackend


def run_smoke(scene, output, backend, steps=6, seed=0):
    scene=Path(scene).resolve(); output=Path(output).resolve(); output.mkdir(parents=True,exist_ok=False)
    env=None
    def record(name, commit):
        for camera,frame in commit.policy.images.items():
            if frame.shape!=(240,320,3) or frame.dtype!=np.uint8 or frame.std()<1:
                raise AssertionError(f'Invalid RGB image: {camera}')
            Image.fromarray(frame).save(output/f'{name}_{camera}.png')
        if commit.policy.state.shape!=(14,) or not np.isfinite(commit.policy.state).all():
            raise AssertionError('Invalid policy state')
        if commit.privileged is None:raise AssertionError('Missing privileged features')
        result={'state':commit.policy.state.tolist(),'time_s':commit.simulation_time_s,'ended':commit.environment_ended,'features':dataclasses.asdict(commit.privileged)}
        if hasattr(env.env, 'physics_diagnostics'):
            result['physics_diagnostics'] = env.env.physics_diagnostics()
        (output/f'{name}.json').write_text(json.dumps(result,indent=2))
        return result
    try:
        env=DirectBackend(scene=scene,mapping=scene/'mapping.json',task=scene/'task.yaml',seed=seed,backend=backend)
        first=env.reset();initial=record('reset_0',first);states=[]
        action=first.policy.state.copy();action[7]+=0.08;action[13]+=0.4
        for i in range(steps):
            commit=env.step(action);states.append(record(f'step_{i:03d}',commit))
            if commit.environment_ended:raise AssertionError(f'Episode terminated during smoke at {i}')
        last=env.reset();final=record('reset_1',last)
        if not np.allclose(first.policy.state,last.policy.state,atol=1e-5,rtol=0):raise AssertionError('Reset state did not reproduce')
        if max(abs(s['state'][7]-initial['state'][7]) for s in states)<1e-3:raise AssertionError('Robot did not respond to command')
        if abs(states[-1]['state'][13]-initial['state'][13])<.01:raise AssertionError('Coupled gripper did not respond')
        if initial['features']['selected']!=final['features']['selected']:raise AssertionError('Reset privileged geometry did not reproduce')
        if 'physics_diagnostics' in initial:
            support = summarize_support(initial, states)
            (output/'support_stability.json').write_text(json.dumps(support,indent=2))
            if any(v['max_axis_tilt_change_deg']>3.0 for v in support.values()):
                raise AssertionError('Passive object support tilt exceeded 3 degrees; see support_stability.json')
        for camera in first.policy.images:
            error=np.abs(first.policy.images[camera].astype(float)-last.policy.images[camera].astype(float)).mean()
            if error>3:raise AssertionError(f'Reset camera differs: {camera}: {error}')
        reset_camera_errors={camera:float(np.abs(first.policy.images[camera].astype(float)-last.policy.images[camera].astype(float)).mean()) for camera in first.policy.images}
        report={'reset_camera_mean_absolute_errors':reset_camera_errors,'status':'passed','backend':backend,'steps':steps,'initial':initial,'final':final,'states':states}
        (output/'smoke_result.json').write_text(json.dumps(report,indent=2));return 0
    except BaseException:
        import traceback
        (output/'smoke_error.txt').write_text(traceback.format_exc());raise
    finally:
        # Kit may terminate the interpreter in close(); persist evidence first.
        if env is not None:
            env.close()
            env.shutdown_runtime()


def summarize_support(initial, states):
    """Measure vertical-axis support drift for this mild, noncontact smoke."""
    def axis(quat):
        w,x,y,z=np.asarray(quat,dtype=float)
        return np.array([2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)])
    result={}
    for path, obj in initial['physics_diagnostics']['objects'].items():
        start_axis=axis(obj['quaternion_wxyz']);start_axis/=np.linalg.norm(start_axis)
        angles=[];distances=[]
        for state in states:
            current=state['physics_diagnostics']['objects'][path]
            direction=axis(current['quaternion_wxyz']);direction/=np.linalg.norm(direction)
            angles.append(float(np.degrees(np.arccos(np.clip(np.dot(start_axis,direction),-1,1)))))
            distances.append(float(np.linalg.norm(np.array(current['position'])-obj['position'])))
        result[path]={'max_axis_tilt_change_deg':max(angles),'max_position_drift_m':max(distances)}
    return result


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--backend',choices=('mujoco','isaacsim'),required=True);p.add_argument('--steps',type=int,default=6)
    a=p.parse_args();return run_smoke(a.scene,a.output,a.backend,a.steps)


if __name__=='__main__':
    raise SystemExit(main())
