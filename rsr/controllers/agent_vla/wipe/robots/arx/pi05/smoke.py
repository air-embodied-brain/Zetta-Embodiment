"""20 Hz deployment smoke, with an explicit standalone FK-fixture option.

The fixture tests integration, not the trained policy. Live mode uses the actual
Pi0.5 endpoint and records conversion rejection without executing any chunk.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np

from robots.arx.gateway.policy import load_policy_contract, make_predictor
from .execution import load_execution


def fixture_server(contract_path, host, port):
    from scipy.spatial.transform import Rotation
    from .server import Service, serve
    c = load_policy_contract(contract_path)
    execution = load_execution(c)
    capability = dict(schema_version='arx.pi05.lift.v1',model='pi05-lift-rtc-v2-7000',
        state_dim=17,action_dim=16,internal_action_dim=32,action_horizon=50,
        action_hz=20,rtc_inference_delay=0,camera_names=['head','left_wrist','right_wrist'],
        **{key:getattr(c,key) for key in ('norm_stats_sha256','params_metadata_sha256','tokenizer_sha256')})

    class FixturePolicy:
        processing = SimpleNamespace(metadata=lambda:capability)

        def predict(self, images, state, prompt, seed):
            command = np.array([channel.to_command(value) for channel,value in
                zip(execution.config.calibration.state_channels,state[:14])])
            actions=[]
            for i in range(50):
                row=[]
                for index,(offset,kin) in enumerate(zip((0,7),execution.adapter.solvers)):
                    q=command[offset:offset+6].copy();q[0]+=(i+1)*.0005
                    arm=(execution.config.calibration.left,execution.config.calibration.right)[index]
                    if arm.sdk_kinematics:
                        q=np.array([execution.config.calibration.state_channels[offset+j].to_sdk(v)
                                    for j,v in enumerate(q)])
                    pos,rot,_=kin.fk(q)
                    pose=np.eye(4);pose[:3,3]=pos;pose[:3,:3]=rot
                    pose=(np.linalg.inv(arm.control_from_training.matrix())@pose
                          @np.linalg.inv(arm.training_tcp_from_control_tcp.matrix()))
                    pos=pose[:3,3];xyzw=Rotation.from_matrix(pose[:3,:3]).as_quat()
                    row.extend([*pos,*xyzw[[3,0,1,2]],max(0.,state[offset+6]-(i+1)*.002)])
                actions.append(row)
            return np.asarray(actions,dtype=np.float32), dict(fixture=True,seed=seed)

    serve(Service(FixturePolicy()),host,port)


def run(args):
    from PIL import Image
    from robots.arx.gateway.backend import DirectBackend
    from robots.arx.gateway.zeva import ZevaPlanner
    c=load_policy_contract(args.contract)
    execution=load_execution(c)
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    execution.write_manifest(output)
    env=None;fixture=None;times=[]
    try:
        if args.fixture:
            log=(output/'fixture_server.log').open('w')
            fixture=subprocess.Popen([sys.executable,'-m',__spec__.name,
                '--fixture-server','--contract',str(args.contract.resolve()),
                '--host',args.host,'--port',str(args.port)],stdout=log,stderr=subprocess.STDOUT)
            log.close()
            import zmq
            with zmq.Context() as context:
                for _ in range(100):
                    if fixture.poll() is not None: raise RuntimeError('fixture server exited')
                    with context.socket(zmq.REQ) as socket:
                        from robots.arx.cosmos_edge_client import packb
                        socket.setsockopt(zmq.LINGER,0);socket.connect(f'tcp://{args.host}:{args.port}')
                        socket.send(packb({'endpoint':'ping'}))
                        if socket.poll(100): socket.recv();break
                else: raise TimeoutError('fixture server readiness timeout')
        env=DirectBackend(scene=args.scene,mapping=args.scene/'mapping.json',task=args.scene/'task.yaml',
                          seed=0,backend=args.backend,policy_execution=execution)
        commit=env.reset();initial=commit
        assert commit.policy.model_state.shape==(17,)
        for name,frame in commit.policy.images.items():
            assert frame.dtype==np.uint8 and frame.shape==(240,320,3) and frame.std()>1, name
            Image.fromarray(frame).save(output/f'reset_{name}.png')
        predictor=make_predictor(contract=c,execution=execution,host=args.host,port=args.port,
            task=env.env.task,timeout_s=args.timeout,inference_seed=42)
        planner=ZevaPlanner(predictor,lambda:commit.policy,
                           execution_steps=env.env.task.execution_steps,action_horizon=50)
        plan=planner.prepare(SimpleNamespace(max_chunks=args.chunks),None)
        states=[]
        started=time.monotonic()
        while True:
            targets=plan.next_targets(None)
            if targets is None:break
            for target in targets:
                before=commit.simulation_time_s
                commit=env.step(target)
                times.append(commit.simulation_time_s-before)
                states.append(commit.policy.state.tolist())
                if commit.environment_ended: raise RuntimeError('episode ended during integration smoke')
        assert np.allclose(times,.05,rtol=0,atol=1e-8)
        delta=commit.policy.state-initial.policy.state
        if args.fixture:
            assert all(abs(delta[i])>.001 for i in (0,7)), delta.tolist()
        reset=env.reset()
        np.testing.assert_allclose(reset.policy.state,initial.policy.state,rtol=0,atol=1e-5)
        report=dict(status='passed',backend=args.backend,fixture=args.fixture,
            scope='provisional simulator integration; not SDK calibration or task success',
            steps=len(times),simulated_duration_s=sum(times),sample_intervals_s=times,
            wall_elapsed_s=time.monotonic()-started,state_delta=delta.tolist(),states=states,
            commands_per_sample=3,physics_steps_per_command=10,reset_reproduced=True)
        (output/'smoke_result.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({key:value for key,value in report.items() if key not in ('states','sample_intervals_s')}),flush=True)
    except BaseException as exc:
        import traceback
        (output/'smoke_error.txt').write_text(traceback.format_exc())
        (output/'smoke_result.json').write_text(json.dumps(dict(
            status='failed', backend=args.backend, fixture=args.fixture,
            scope='provisional simulator integration; not SDK calibration or task success',
            steps=len(times), simulated_duration_s=sum(times),
            error_type=type(exc).__name__, error=str(exc)),indent=2)+'\n')
        raise
    finally:
        if fixture is not None:
            fixture.terminate()
            try:fixture.wait(timeout=10)
            except subprocess.TimeoutExpired:fixture.kill();fixture.wait()
        if env is not None:env.close();env.shutdown_runtime()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contract',type=Path,required=True)
    p.add_argument('--scene',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--backend',choices=('mujoco','isaacsim'),default='mujoco')
    p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=5582)
    p.add_argument('--chunks',type=int,default=2);p.add_argument('--timeout',type=float,default=120)
    p.add_argument('--fixture',action='store_true')
    p.add_argument('--fixture-server',action='store_true')
    a=p.parse_args()
    if a.fixture_server:return fixture_server(a.contract,a.host,a.port)
    if a.scene is None or a.output is None or a.chunks<1:p.error('scene, new output and positive chunks required')
    return run(a)


if __name__=='__main__':main()
