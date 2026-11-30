"""Persistent host robot session. Local Codex attaches over SSH; no model process here."""
import argparse
import concurrent.futures
import json
import math
import os
from pathlib import Path
import queue
import re
import signal
import socket
import socketserver
import subprocess
import sys
import threading
import time
import uuid

PROJECT = Path(__file__).resolve().parents[2]
RUNTIME = PROJECT/'runtime'
DEFAULT_PYTHON = '/home/user/miniconda3/envs/zetta-isaacsim/bin/python'
OPENROUTER_KEY = PROJECT/'.secrets/openrouter-api-key'

def gemini_router():
    # Operator proxy currently listens on IPv6 loopback only; credentials stay host-owned.
    os.environ['HTTP_PROXY'] = 'http://[::1]:8891'
    os.environ['HTTPS_PROXY'] = 'http://[::1]:8891'
    os.environ['http_proxy'] = 'http://[::1]:8891'
    os.environ['https_proxy'] = 'http://[::1]:8891'
    from services.controller.gemini import GeminiRouter, load_key
    return GeminiRouter(load_key(OPENROUTER_KEY)) if OPENROUTER_KEY.is_file() else None


def atomic(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n')
    temp.chmod(0o600);temp.replace(path)

def publish_initial(path, value):
    """Publish complete JSON without replacing a child lifecycle record."""
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.initial')
    try:
        temporary.write_text(json.dumps(value,indent=2)+'\n')
        temporary.chmod(0o600)
        try:os.link(temporary,path)
        except FileExistsError:return False
        return True
    finally:
        temporary.unlink(missing_ok=True)

def session_root(value):
    root=Path(value).resolve()
    if not root.is_relative_to(RUNTIME.resolve()) or root == RUNTIME.resolve():
        raise ValueError('Session must be under repository runtime/')
    return root

def process_identity(pid):
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return None if fields[0]=='Z' else fields[19]
    except (OSError,IndexError): return None

def state(root):
    root=session_root(root)
    value=json.loads((root/'host.json').read_text())
    alive=bool(value.get('process_identity')) and process_identity(value['pid'])==value.get('process_identity')
    value['alive']=alive
    if not alive and value['status'] in ('launching','starting','ready','stopping'):
        value['status']='exited'
    return value

def create(args):
    """Serialize trial launches and preserve diagnosable failures without deleting work."""
    import fcntl
    RUNTIME.mkdir(parents=True,exist_ok=True)
    with (RUNTIME/'.trial-create.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        previous=getattr(args,'continue_from',None)
        if previous:
            previous=session_root(previous)
            metadata=previous/'exploration.json'
            identity=json.loads(metadata.read_text())['exploration_id'] if metadata.exists() else previous.name
            for path in RUNTIME.glob('*/exploration.json'):
                if json.loads(path.read_text()).get('exploration_id')!=identity:continue
                if (path.parent/'host.json').exists() and state(path.parent)['alive']:
                    raise ValueError('Exploration already has a live trial: '+str(path.parent))
        root=session_root(RUNTIME/args.name)
        existed=root.exists()
        try:return _create(args)
        except BaseException as exc:
            if root.exists() and not existed:
                current=json.loads((root/'host.json').read_text()) if (root/'host.json').exists() else {}
                if not current.get('process_identity') or process_identity(current.get('pid',0))!=current.get('process_identity'):
                    atomic(root/'host.json',{'root':str(root),'workspace':str(root/'agent-workspace'),'pid':0,'process_identity':None,'status':'failed','error':repr(exc),'finished_at':time.time(),'retry':'Use a fresh trial name; preserved files are never overwritten'})
            raise

def _create(args):
    from services.controller.config import Configuration
    from services.workspace import Setup, build, recipe_for
    from services.workspace.task import write_task
    from services import skill_library
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,40}',args.name): raise ValueError('Invalid name (1..40 characters)')
    if not math.isfinite(args.fps) or not 0 < args.fps <= 10: raise ValueError('fps must be in (0, 10]')
    from .exploration_mode import selection
    mode=getattr(args,'mode',None);demo=getattr(args,'demo',None)
    previous=getattr(args,'continue_from',None)
    if previous:
        prior=Configuration.load(session_root(previous)/'configuration.json')
        selected=prior.backend_options.get('exploration',{'mode':'manual','demo_path':None})
        if mode is None: mode=selected['mode']
        if demo is None and mode==selected['mode']: demo=selected.get('demo_path')
    simulation_mode=getattr(args,'simulation_mode',None) or (prior.backend_options.get('simulation_mode','on_demand') if previous else 'on_demand')
    exploration=selection(mode or 'manual',demo)
    zeva = prior.backend_options.get('zeva') if previous else None
    if getattr(args, 'zeva_config', None):
        import sys
        sys.path.insert(0, str(Path(args.export_path).resolve().parent))
        from export.zeva import load_options
        zeva = load_options(args.zeva_config)
    root=session_root(RUNTIME/args.name);root.mkdir(parents=True,mode=0o700,exist_ok=False)
    config=Configuration(root=root,task=args.name,robot='arx',agent_cli='codex',
                         backend_options={**({'zeva':zeva} if zeva else {}),'simulation_mode':simulation_mode,'robot_self_collision':True,'episode_step_limit':None,'exploration':exploration,'episode':str(Path(args.episode).resolve()),'export_path':args.export_path,'headless':True,**({'task_file':str(Path(args.task_file).resolve())} if args.task_file else {}),**({'initial_robot_state':json.loads(args.initial_robot_state_json)} if args.initial_robot_state_json else {}),**({'robo_work':json.loads(Path(args.work_json).read_text())} if getattr(args,'work_json',None) else {}),'behavior':{'decision_trace':args.decision_trace,'stale_guard':args.stale_guard}},
                         agent_python=args.agent_python,subagents=0,session_seconds=args.seconds)
    atomic(root/'configuration.json',config.to_dict())
    workspace=root/'agent-workspace'
    build(recipe_for(),Setup.from_config(config,gemini=gemini_router() is not None),workspace)
    write_task(config,workspace)
    if config.backend_options.get('robo_work'):
        work=config.backend_options['robo_work']
        atomic(workspace/'ROBO_WORK.json',work)
        if work['kind']=='normal': atomic(workspace/'parameterization.json',work['parameterization'])
        else:
            atomic(workspace/'reset-target.json',work['target'])
            atomic(workspace/'reset-evaluator.json',{'evaluator':'reset_pose_alignment_v1','parameters':work['target']})
            with (workspace/'TASK.md').open('a') as task:
                task.write('\n## Exact reset targets (world metres, wxyz, radians)\n```json\n'+json.dumps(work['target'],indent=2)+'\n```\n')
        with (workspace/'AGENTS.md').open('a') as out:
            out.write('\n## Env-managed assignment\nRead ROBO_WORK.json. Execute only this assignment. Normal and reset memories are separate. Before returning, call arx_save_end_scene and report its path/hash, raw evaluation, evidence and append lessons/TIPS/PROGRESS/RUNS. Do not start another trial or teleport the robot: the Env agent owns lifecycle and next parameters. Reset success is a candidate for independent Env verification.\n')
    if args.decision_trace:
        with (workspace/'MCP_SESSION.md').open('a') as out:
            out.write('\nDecision-trace ablation enabled: include a concise decision_trace with action calls (evidence, intent, expected effect and verification). This is experimental guidance, not a required argument.\n')
    if args.stale_guard!='off':
        with (workspace/'MCP_SESSION.md').open('a') as out:
            out.write('\nStale-reference ablation: '+args.stale_guard+'. Action frame/revision references remain optional.\n')
    for name in ('memory','code','output','runtime/frames','tmp','.pylib'):
        (workspace/name).mkdir(parents=True,exist_ok=True)
    skill_library.checkout(config,workspace)
    if getattr(args, "continue_from", None):
        from .continuation import inherit
        inherit(root,session_root(args.continue_from),state)
    else:
        from .continuation import initialize
        initialize(root)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',
             ARX_ISAAC_GPU=str(args.gpu),HOME=str(root/'host-home'),XDG_CACHE_HOME=str(root/'host-cache'),
             XDG_DATA_HOME=str(root/'host-data'),XDG_CONFIG_HOME=str(root/'host-config'),
             TMPDIR=str(root/'tmp'))
    for key in ('HOME','XDG_CACHE_HOME','XDG_DATA_HOME','XDG_CONFIG_HOME','TMPDIR'):
        Path(env[key]).mkdir(parents=True,exist_ok=True)
    command=[args.host_python,'-B','-m','services.arx.host','serve','--root',str(root),'--fps',str(args.fps)]
    with (root/'frontend.log').open('ab') as log:
        proc=subprocess.Popen(command,cwd=PROJECT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    # Fully written atomic no-replace publication: observers never see partial
    # JSON, and a faster child readiness record always wins.
    publish_initial(root/'host.json',{'root':str(root),'workspace':str(workspace),'socket':str(root/'robot.sock'),'pid':proc.pid,'process_identity':process_identity(proc.pid),'instance_id':None,'status':'launching','agent_python':args.agent_python,'log':str(root/'frontend.log')})
    # Child writes host.json before importing Isaac. Never overwrite its readiness record.
    for _ in range(100):
        if (root/'host.json').exists(): return state(root)
        if proc.poll() is not None: raise RuntimeError('Host exited; inspect '+str(root/'frontend.log'))
        time.sleep(.1)
    return {'root':str(root),'pid':proc.pid,'status':'launching','log':str(root/'frontend.log')}

def serve(args):
    from services.controller.config import Configuration
    from services.controller.session import Session
    from services.controller.frontend import Frontend, tool
    from services.controller import operator
    from services.arx.backend import ArxBackend
    from services.arx.recording import Recording,serve_http
    root=session_root(args.root);config=Configuration.load(root/'configuration.json')
    owner=Session(config) # exclusive ownership before changing any lifecycle/socket
    socket_path=root/'robot.sock'
    if len(str(socket_path).encode())>=104: owner.close();raise ValueError('Session socket path too long')
    record={'root':str(root),'workspace':str(root/'agent-workspace'),'socket':str(socket_path),
            'pid':os.getpid(),'process_identity':process_identity(os.getpid()),
            'instance_id':uuid.uuid4().hex,'status':'starting','started_at':time.time(),
            'episode':config.backend_options['episode'],'fps':args.fps,'agent_python':config.agent_python,
            'log':str(root/'frontend.log')}
    atomic(root/'host.json',record)
    stopping=threading.Event()
    signal.signal(signal.SIGTERM,lambda *_: stopping.set())
    signal.signal(signal.SIGINT,lambda *_: stopping.set())
    backend=None;http=None;server=None;scope_servers=[];api_worker=None;zeva_service=None
    try:
        if config.backend_options.get('zeva', {}).get('service'):
            from dataclasses import replace
            from .zeva_service import ZevaService
            zeva_service = ZevaService(root, config.backend_options['export_path'],
                                      config.backend_options['zeva'], os.environ.get('ARX_ISAAC_GPU', '0'))
            zeva = zeva_service.start(stopping)
            config = replace(config, backend_options={**config.backend_options, 'zeva': zeva})
            atomic(root/'configuration.json', config.to_dict())
        backend=ArxBackend(config);backend.start()
        recording=Recording(root/'agent-workspace/runtime/frames',args.fps,instance_id=record['instance_id'])
        from .features import Features, READ_TOOLS
        features=Features(backend,recording,config.backend_options.get('behavior',{}))
        original_observe=backend._session.observe
        def observe():
            started=time.monotonic()
            value=features.capture(original_observe())
            recording.save(value)
            recording.next_at=started+recording.interval
            return value
        backend._session.observe=observe
        collision_logged=0
        def tick():
            nonlocal collision_logged
            if stopping.is_set(): raise InterruptedError('Host stopping')
            if time.time()-record['started_at']>=config.session_seconds:
                stopping.set();raise InterruptedError('Session time limit reached')
            monitor=getattr(backend._session,'collision_monitor',None)
            if monitor and monitor.sequence>collision_logged:
                with (root/'self-collision.jsonl').open('a') as out:
                    for event in monitor.events:
                        if event['sequence']>collision_logged:out.write(json.dumps(event)+'\n')
                collision_logged=monitor.sequence
            if recording.due(): observe()
        original_step=backend._session.step
        def step(*a,**kw):
            features.revision+=1
            result=original_step(*a,**kw);tick();return result
        backend._session.step=step
        mode=config.backend_options.get('simulation_mode','on_demand')
        if mode not in ('on_demand','continuous'):raise ValueError('Invalid simulation_mode')
        idle_next=time.monotonic()
        control_dt=(float(backend._session.config['physics_dt'])*int(backend._session.config.get('commands_per_action',4))*int(backend._session.config.get('physics_steps_per_command',10))) if mode=='continuous' else .05
        def background():
            nonlocal idle_next
            if mode=='continuous' and time.monotonic()>=idle_next:
                # Isaac always runs on its owner thread. Hold the last joint target;
                # never freeze task objects or replay commands after model latency.
                backend._session.step(backend._session._last_command.copy(),observe=False)
                idle_next=time.monotonic()+max(0,control_dt)
            else:tick()
        backend.zeva_idle = background
        original_wait=operator.wait
        def wait(*a,**kw):
            def sleep(seconds):
                deadline=time.monotonic()+seconds
                while time.monotonic()<deadline:
                    background();time.sleep(min(.01,max(0,deadline-time.monotonic())))
            return original_wait(*a,**kw,sleep=sleep)
        operator.wait=wait
        # Render products can report empty buffers on their first few frames.
        # Warm only observations: no physics step or motion retry.
        warm_deadline=time.monotonic()+120
        while True:
            try:
                observe();break
            except RuntimeError as exc:
                if 'invalid camera buffers' not in str(exc) or time.monotonic()>=warm_deadline or stopping.is_set():
                    raise
                print('Waiting for camera render products:',exc,flush=True)
                time.sleep(.2)
        # Reset readiness includes the scoring path: a camera-only bootstrap
        # cannot prove the restored articulation still has a valid tensor view.
        if config.backend_options.get('robo_work',{}).get('kind')=='reset':
            backend._session.evaluate()
            backend._session.world.render()
            backend._session.robot.get_joint_velocities()
            observe()
        frontend=Frontend(owner,backend,gemini_router(),started_at=record['started_at'])
        from .access import ScopedFrontend
        scoped={role:ScopedFrontend(frontend,role) for role in ('agent','controller','assistance')}
        api_worker=concurrent.futures.ThreadPoolExecutor(max_workers=1,thread_name_prefix='gemini-io')
        token=uuid.uuid4().hex
        http=serve_http(recording,token)
        requests=queue.Queue(maxsize=16)
        connection_lock=threading.Lock();controller_connections=0
        # Optional Env-only owner-thread control for Env-managed Pen sessions.
        # The Robo MCP tool list and motion execution remain unchanged.
        env_bridge=None
        work=config.backend_options.get('robo_work') or {}
        sid=work.get('session_id','');rid=work.get('request_id','')
        if re.fullmatch(r'pen-insert-20261106-n0[0-8]',sid):
            from services.arx.env_agent.rax_env_host_bridge import EnvHostBridge
            from services.arx.env_agent.rax_in_place_reset import reset_pen_candidate
            def controller_active():
                with connection_lock:return controller_connections>0
            def invalidate_revision():features.revision+=1
            env_bridge=EnvHostBridge(root,record['instance_id'],sid,rid,session=backend._session,
                reset=reset_pen_candidate,advance_revision=invalidate_revision,controller_active=controller_active)
        elif re.fullmatch(r'pen-insert-20261106-r0[1-8]',sid):
            from services.arx.env_agent.rax_reset_observation_bridge import RaxResetObservationBridge
            def controller_active():
                with connection_lock:return controller_connections>0
            env_bridge=RaxResetObservationBridge(root,record['instance_id'],sid,rid,session=backend._session,
                controller_active=controller_active)
        def effective_scope(role):
            with connection_lock:return 'assistance' if role=='agent' and controller_connections else role
        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                nonlocal controller_connections
                controller=self.server.access_role=='controller'
                if controller:
                    with connection_lock:controller_connections+=1
                try:self.dispatch()
                finally:
                    if controller:
                        with connection_lock:controller_connections-=1
            def dispatch(self):
                while not stopping.is_set():
                    line=self.rfile.readline(8*1024*1024+1)
                    if not line or len(line)>8*1024*1024: return
                    try:
                        request=json.loads(line)
                        if self.server.access_role!='env' and request.get('method')=='tools/call' and request.get('params',{}).get('name') in READ_TOOLS:
                            response=scoped[effective_scope(self.server.access_role)].filter_reply(features.respond_read(request),request)
                            self.wfile.write(json.dumps(response,allow_nan=False).encode()+b'\n');self.wfile.flush();continue
                    except (ValueError,AttributeError):pass
                    future=concurrent.futures.Future()
                    try: requests.put_nowait((line,future,effective_scope(self.server.access_role)))
                    except queue.Full: return
                    try:
                        result=future.result()
                        if result is not None:
                            self.wfile.write(json.dumps(result,allow_nan=False).encode()+b'\n');self.wfile.flush()
                    except (OSError,concurrent.futures.CancelledError): return
        class Server(socketserver.ThreadingUnixStreamServer):
            daemon_threads=True
        socket_path.unlink(missing_ok=True)
        server=Server(str(socket_path),Handler);server.access_role='agent';os.chmod(socket_path,0o600)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        for role in ('controller','assistance'):
            path=root/(role+'.sock');path.unlink(missing_ok=True)
            srv=Server(str(path),Handler);srv.access_role=role;os.chmod(path,0o600)
            threading.Thread(target=srv.serve_forever,daemon=True).start();scope_servers.append((srv,path))
            record[role+'_socket']=str(path)
        if env_bridge is not None:
            path=root/'env.sock';path.unlink(missing_ok=True)
            srv=Server(str(path),Handler);srv.access_role='env';os.chmod(path,0o600)
            threading.Thread(target=srv.serve_forever,daemon=True).start();scope_servers.append((srv,path))
            record['env_socket']=str(path)
        record['simulation_mode']=mode
        record.update(status='ready' ,ready_at=time.time(),http_port=http.server_port,http_token=token)
        atomic(root/'host.json',record)
        active=None
        while not stopping.is_set():
            background()
            if active is not None:
                job,reply=active
                if job.done():
                    try:reply.set_result(job.result())
                    except BaseException as exc:reply.set_exception(exc)
                    active=None
                else:time.sleep(.005)
                continue
            try:line,future,role=requests.get(timeout=.01)
            except queue.Empty:continue
            if not future.set_running_or_notify_cancel():continue
            try:request=json.loads(line)
            except (ValueError,UnicodeError):request={}
            if role=='env':
                try:result=env_bridge.handle(request)
                except Exception as exc:result={'status':'error','error_type':type(exc).__name__}
                future.set_result(result)
                idle_next=time.monotonic()+control_dt
                continue
            if mode=='continuous' and request.get('method')=='tools/call' and request.get('params',{}).get('name')=='gemini_generate':
                # Only provider I/O leaves the owner thread. No worker touches Isaac.
                active=(api_worker.submit(scoped[role].respond,line),future)
            else:
                future.set_result(scoped[effective_scope(role)].respond(line))
                idle_next=time.monotonic()+control_dt
        record['status']='stopping'
    except InterruptedError:
        record['status']='stopping'
    except BaseException as exc:
        record.update(status='failed',error=repr(exc))
        raise
    finally:
        record['finished_at']=time.time()
        if backend and getattr(backend,'_started',False):
            try:
                from .end_state import save
                atomic(root/'end-scene-manifest.json',save(backend._session,root/'last-end-scene.json'))
            except Exception as exc: atomic(root/'end-scene-manifest.json',{'status':'failed','error':repr(exc)})
        if backend:
            try: atomic(root/'trial-result.json',{'instance_id':record['instance_id'],'evaluation':backend._session.evaluate(),'steps':backend._session._steps,'finished_at':record['finished_at']})
            except Exception as result_error: atomic(root/'trial-result.json',{'error':repr(result_error),'finished_at':record['finished_at']})
        # Persist and release transport before Isaac close (Kit may terminate Python).
        if record['status']!='failed': record['status']='closed'
        atomic(root/'host.json',record)
        if (root/'trial-result.json').exists():
            (root/'agent-workspace/output').mkdir(parents=True,exist_ok=True)
            atomic(root/'agent-workspace/output/trial-result.json',json.loads((root/'trial-result.json').read_text()))
        for srv,path in scope_servers:
            srv.shutdown();srv.server_close();path.unlink(missing_ok=True)
        if api_worker:api_worker.shutdown(wait=False,cancel_futures=True)
        if server: server.shutdown();server.server_close()
        if http: http.shutdown();http.server_close()
        socket_path.unlink(missing_ok=True)
        try:
            if zeva_service: zeva_service.close()
            if backend: backend.close()
        finally: owner.close()

def stop(root):
    info=state(root)
    if info['alive']:
        os.kill(info['pid'],signal.SIGTERM)
        return {**info,'status':'stop_requested'}
    return info

def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='cmd',required=True)
    p=sub.add_parser('start')
    p.add_argument('--name',required=True);p.add_argument('--episode',required=True)
    p.add_argument('--work-json',help='Host-owned managed work manifest')
    p.add_argument('--continue-from',help='Stopped prior trial root; carry same-task memory/code')
    p.add_argument('--mode',choices=['manual','demo'],default=None)
    p.add_argument('--demo',help='Absolute demonstration file/directory on H20; required in demo mode')
    p.add_argument('--task-file',help='Explicit task instruction Markdown on H20')
    p.add_argument('--initial-robot-state-json',help='Absolute initial-state overrides as JSON')
    p.add_argument('--simulation-mode',choices=['on_demand','continuous'],default=None)
    p.add_argument('--stale-guard',choices=['off','advisory','strict'],default='off')
    p.add_argument('--decision-trace',action='store_true')
    p.add_argument('--zeva-config', help='Host-side JSON with external Zeva host, port and model contract')
    p.add_argument('--export-path',default='/opt/zetta-rsr/code/Agentic-Embodied/export')
    p.add_argument('--host-python',default=DEFAULT_PYTHON);p.add_argument('--agent-python',default='/usr/bin/python3')
    p.add_argument('--gpu',default='0');p.add_argument('--fps',type=float,default=1);p.add_argument('--seconds',type=int,default=14400)
    for name in ('status','stop'):
        sub.add_parser(name).add_argument('--root',required=True)
    p=sub.add_parser('serve');p.add_argument('--root',required=True);p.add_argument('--fps',type=float,default=1)
    args=parser.parse_args()
    if args.cmd=='serve': serve(args);return
    result=create(args) if args.cmd=='start' else stop(args.root) if args.cmd=='stop' else state(args.root)
    print(json.dumps(result))
if __name__=='__main__': main()
