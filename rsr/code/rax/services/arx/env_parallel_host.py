"""Persistent host robot session. Local Codex attaches over SSH; no model process here."""
import shutil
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
    # The Env-agent host runs without a model; Robo-agent integration is separate.
    return None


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
    root=session_root(RUNTIME/args.name);root.mkdir(parents=True,mode=0o700,exist_ok=False)
    config=Configuration(root=root,task=args.name,robot='arx',agent_cli='codex',
                         backend_options={'episode':str(Path(args.episode).resolve()),'export_path':args.export_path,'headless':True,**({'task_file':str(Path(args.task_file).resolve())} if args.task_file else {}),**({'initial_robot_state':json.loads(args.initial_robot_state_json)} if args.initial_robot_state_json else {}),'behavior':{'decision_trace':args.decision_trace,'stale_guard':args.stale_guard}},
                         agent_python=args.agent_python,subagents=0,session_seconds=args.seconds)
    atomic(root/'configuration.json',config.to_dict())
    workspace=root/'agent-workspace'
    build(recipe_for(),Setup.from_config(config,gemini=True),workspace)
    write_task(config,workspace)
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
    command=[args.host_python,'-B','-m','services.arx.env_parallel_host','serve','--root',str(root),'--fps',str(args.fps)]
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
    backend=None;http=None;server=None
    try:
        backend=ArxBackend(config);backend.start()
        contract_path = Path(config.backend_options['episode']) / 'env_reset_contract.json'
        candidate = json.loads(contract_path.read_text()) if contract_path.is_file() else None
        if candidate is not None:
            from services.arx.env_reset_observation import apply_lighting
            apply_lighting(backend._session, candidate)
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
        next_disk_check = [0.0]
        def tick():
            if stopping.is_set(): raise InterruptedError('Host stopping')
            if time.monotonic() >= next_disk_check[0]:
                next_disk_check[0] = time.monotonic() + 5
                if shutil.disk_usage(root).free < 5 * 1024**3:
                    raise RuntimeError('服务器 /data4 可用空间不足 5 GiB，停止录制以保护共享磁盘')
            if time.time()-record['started_at']>=config.session_seconds:
                stopping.set();raise InterruptedError('Session time limit reached')
            if recording.due(): observe()
        original_step=backend._session.step
        def step(*a,**kw):
            features.revision+=1
            result=original_step(*a,**kw);tick();return result
        backend._session.step=step
        original_wait=operator.wait
        def wait(*a,**kw):
            def sleep(seconds):
                deadline=time.monotonic()+seconds
                while time.monotonic()<deadline:
                    tick();time.sleep(min(.05,max(0,deadline-time.monotonic())))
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
        if candidate is not None:
            from services.arx.env_reset_observation import capture_reset_observation
            measured = capture_reset_observation(backend._session, candidate,
                episode_instance_id=record['instance_id'], simulation_step=int(backend._session._steps))
            atomic(root / 'env-reset-observation.json', measured)
        frontend=Frontend(owner,backend,gemini_router(),started_at=record['started_at'])
        token=uuid.uuid4().hex
        http=serve_http(recording,token)
        requests=queue.Queue(maxsize=16)
        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                while not stopping.is_set():
                    line=self.rfile.readline(8*1024*1024+1)
                    if not line or len(line)>8*1024*1024: return
                    try:
                        request=json.loads(line)
                        if request.get('method')=='tools/call' and request.get('params',{}).get('name') in READ_TOOLS:
                            response=features.respond_read(request)
                            self.wfile.write(json.dumps(response,allow_nan=False).encode()+b'\n');self.wfile.flush()
                            continue
                    except (ValueError,AttributeError):pass
                    future=concurrent.futures.Future()
                    try: requests.put_nowait((line,future))
                    except queue.Full: return
                    try:
                        result=future.result()
                        if result is not None:
                            self.wfile.write(json.dumps(result,allow_nan=False).encode()+b'\n');self.wfile.flush()
                    except (OSError,concurrent.futures.CancelledError): return
        class Server(socketserver.ThreadingUnixStreamServer):
            daemon_threads=True
        socket_path.unlink(missing_ok=True)
        server=Server(str(socket_path),Handler);os.chmod(socket_path,0o600)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        record.update(status='ready',ready_at=time.time(),http_port=http.server_port,http_token=token)
        atomic(root/'host.json',record)
        while not stopping.is_set():
            tick()
            try: line,future=requests.get(timeout=.05)
            except queue.Empty: continue
            if future.set_running_or_notify_cancel():
                future.set_result(frontend._respond(line))
        record['status']='stopping'
    except InterruptedError:
        record['status']='stopping'
    except BaseException as exc:
        record.update(status='failed',error=repr(exc))
        raise
    finally:
        record['finished_at']=time.time()
        if backend:
            try: atomic(root/'trial-result.json',{'instance_id':record['instance_id'],'evaluation':backend._session.evaluate(),'steps':backend._session._steps,'finished_at':record['finished_at']})
            except Exception as result_error: atomic(root/'trial-result.json',{'error':repr(result_error),'finished_at':record['finished_at']})
        # Persist and release transport before Isaac close (Kit may terminate Python).
        if record['status']!='failed': record['status']='closed'
        atomic(root/'host.json',record)
        if (root/'trial-result.json').exists():
            (root/'agent-workspace/output').mkdir(parents=True,exist_ok=True)
            atomic(root/'agent-workspace/output/trial-result.json',json.loads((root/'trial-result.json').read_text()))
        if server: server.shutdown();server.server_close()
        if http: http.shutdown();http.server_close()
        socket_path.unlink(missing_ok=True)
        try:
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
    p.add_argument('--continue-from',help='Stopped prior trial root; carry same-task memory/code')
    p.add_argument('--task-file',help='Explicit task instruction Markdown on H20')
    p.add_argument('--initial-robot-state-json',help='Absolute initial-state overrides as JSON')
    p.add_argument('--stale-guard',choices=['off','advisory','strict'],default='off')
    p.add_argument('--decision-trace',action='store_true')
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
