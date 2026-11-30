"""Controlled Isaac/MCP verification against an external scripted hold-policy service."""
from pathlib import Path
from types import SimpleNamespace
import json
import socket
import subprocess
import sys
import time

sys.path.insert(0,'/opt/zetta-rsr/code/Agentic-Embodied')
from local_tests.unit.test_arx_zeva import server, EPISODE
from robots.arx.gateway.policy import load_policy_contract
from services.arx import host
from services.controller.frontend import Frontend

REPO=Path.cwd()
OUT=REPO/'artifacts/zeva-integration-20261119'
name='zeva-verify3-20261119'
root=REPO/'runtime'/name
assert not root.exists()
EPISODE=OUT/'episode'
contract=load_policy_contract(EPISODE/'pi05_backend.json')

def rpc(path,name,arguments):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(180)
        sock.connect(str(path))
        with sock.makefile('rw') as stream:
            stream.write(json.dumps({'jsonrpc':'2.0','id':1,'method':'tools/call',
                                     'params':{'name':name,'arguments':arguments}})+'\n')
            stream.flush()
            result=json.loads(stream.readline())
            assert 'error' not in result,result
            assert not result['result'].get('isError'),result
            text=next(x['text'] for x in result['result']['content'] if x['type']=='text')
            return json.loads(text)

with server(contract) as (port,received):
    config=OUT/'live-zeva.json'
    config.write_text(json.dumps({'host':'127.0.0.1','port':port,
                     'contract':str(EPISODE/'pi05_backend.json'),'timeout_s':10}))
    with (OUT/'live-launch.log').open('w') as log:
        subprocess.run([sys.executable,'-B','-m','services.arx.host','start',
            '--name',name,'--episode',str(EPISODE),'--gpu','0','--fps','.2',
            '--seconds','600','--simulation-mode','continuous','--zeva-config',str(config)],
            stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)
    try:
        deadline=time.monotonic()+240
        while time.monotonic()<deadline:
            info=host.state(root)
            if info['status']=='ready' and info['alive']:
                break
            if info['status']=='failed':
                raise RuntimeError(info)
            time.sleep(1)
        else:
            raise TimeoutError('Isaac startup timed out')
        print('Simulator ready',info['instance_id'],flush=True)
        before=rpc(root/'controller.sock','arx_observe',{})
        outcomes=[]
        for _ in range(2):
            result=rpc(root/'controller.sock','arx.zeva',{'max_chunks':1})
            assert result['status']=='completed',result
            assert result['executed_steps']==30,result
            assert 'evaluation' not in json.dumps(result)
            outcomes.append(result)
            print('Executed Zeva call',result['executed_steps'],flush=True)
        # Existing non-VLA tools remain usable and invalidate cached RTC actions.
        hold=rpc(root/'controller.sock','arx_hold',{})
        again=rpc(root/'controller.sock','arx.zeva',{'max_chunks':1})
        assert again['status']=='completed',again
        assert 'rtc' not in received[-1]['options']
        after=rpc(root/'controller.sock','arx_observe',{})
        assert before['episode_instance_id']==after['episode_instance_id']
        from export.zeva import load_options
        contract_file=root/'agent-workspace/MCP_CONTRACT.json'
        rendered=json.loads(contract_file.read_text())
        assert 'arx.zeva' in rendered['controller_tools']
        summary={'status':'passed','policy_server':'scripted hold policy; no trained-model test',
                 'runtime':str(root),'instance_id':info['instance_id'],'zeva_calls':outcomes+[again],
                 'inference_requests':len(received),
                 'rtc_inference_requests':sum('rtc' in r['options'] for r in received),
                 'steps_before':before['robot_state']['steps'],'steps_after':after['robot_state']['steps'],
                 'simulation_mode':'continuous','rendered_controller_tools':rendered['controller_tools']}
        (OUT/'LIVE_VERIFICATION.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps(summary,indent=2),flush=True)
    finally:
        info=host.stop(root)
        deadline=time.monotonic()+60
        while host.state(root)['alive'] and time.monotonic()<deadline:
            time.sleep(1)
        assert not host.state(root)['alive'],'Verification host did not close'
