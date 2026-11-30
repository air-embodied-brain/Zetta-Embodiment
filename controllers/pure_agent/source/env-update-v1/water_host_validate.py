import json,socket,time
from pathlib import Path
root=Path('/opt/zetta-rsr/code/rax/runtime/env-update-water-v2')
end=time.monotonic()+180
while time.monotonic()<end:
 h=json.loads((root/'host.json').read_text())
 if h['status']=='ready':break
 if h['status'] in ('failed','closed'):raise RuntimeError(h)
 time.sleep(1)
else:raise RuntimeError('not ready')
def req(conn,name,args=None):
 conn.sendall((json.dumps({'jsonrpc':'2.0','id':1,'method':'tools/call','params':{'name':name,'arguments':args or {}}})+'\n').encode());r=json.loads(conn.makefile().readline())['result'];return {'error':r.get('isError',False),'value':json.loads(next(x['text'] for x in r['content'] if x['type']=='text'))}
def open_role(name):
 s=socket.socket(socket.AF_UNIX);s.settimeout(60);s.connect(str(root/(name+'.sock')));return s
with open_role('robot') as agent:
 report={'agent_evaluation':req(agent,'arx_evaluate')}
 with open_role('controller') as controller:
  report['controller_status']=req(controller,'arx_status');report['controller_eval']=req(controller,'arx_evaluate');report['controller_collision']=req(controller,'arx_self_collision');report['agent_eval_during_controller']=req(agent,'arx_evaluate')
  a=req(controller,'arx_observe');time.sleep(2);b=req(controller,'arx_observe');report['physics_idle_delta_s']=b['value']['simulation_time_s']-a['value']['simulation_time_s'];report['controller_observation_keys']=list(b['value'])
  # Zero-delta base command checks controller routing without relocating scene.
  report['controller_base']=req(controller,'arx_move_base',{'delta_xy_m':[0,0]})
 time.sleep(.1);report['agent_eval_after_controller']=req(agent,'arx_evaluate');report['warnings']=req(agent,'arx_self_collision')
Path('/opt/zetta-rsr/code/rax/artifacts/env-update-v1/water-host-validation.json').write_text(json.dumps(report,indent=2));print('DONE',report['physics_idle_delta_s'],flush=True)
