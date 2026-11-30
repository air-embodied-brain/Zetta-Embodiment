import json,socket,time,concurrent.futures
from pathlib import Path
root=Path('/opt/zetta-rsr/code/rax/runtime/env-update-validation-v1')
def rpc(role,name,args=None):
 path=root/({'agent':'robot','controller':'controller','assistance':'assistance'}[role]+'.sock')
 with socket.socket(socket.AF_UNIX) as c:
  c.settimeout(240);c.connect(str(path));c.sendall((json.dumps({'jsonrpc':'2.0','id':1,'method':'tools/call','params':{'name':name,'arguments':args or {}}})+'\n').encode());r=json.loads(c.makefile().readline())
 result=r['result'];value=json.loads(next(x['text'] for x in result['content'] if x['type']=='text'))
 return {'error':result.get('isError',False),'value':value}
def latest():
 r=rpc('controller','arx_recording');return r['value']
report={};report['agent_status']=rpc('agent','arx_status');report['controller_status']=rpc('controller','arx_status')
report['controller_evaluate']=rpc('controller','arx_evaluate');report['assistance_evaluate']=rpc('assistance','arx_evaluate');report['controller_collision']=rpc('controller','arx_self_collision');report['controller_base']=rpc('controller','arx_move_base',{'delta_xy_m':[0,0]})
a=rpc('controller','arx_observe')['value'];time.sleep(2);b=rpc('controller','arx_observe')['value'];report['idle_simulation_delta']=b['simulation_time_s']-a['simulation_time_s'];report['idle_joint_max_delta']=max(abs(a['robot_state']['joints']['positions'][k]-v) for k,v in b['robot_state']['joints']['positions'].items())
with concurrent.futures.ThreadPoolExecutor() as pool:
 start=time.monotonic();f=pool.submit(rpc,'controller','gemini_generate',{'messages':[{'role':'user','content':'Reply with READY only.'}],'max_tokens':16})
 during=[]
 while not f.done():
  time.sleep(.5);r=latest();during.append(r)
 report['gemini']=f.result();report['gemini_wall_s']=time.monotonic()-start
 report['during_gemini_frames']=during
report['small_move']=rpc('controller','arx_move_eef',{'arm':'right','delta_xyz_m':[0,0,.01]})
report['return_move']=rpc('controller','arx_move_eef',{'arm':'right','delta_xyz_m':[0,0,-.01]})
report['base_move']=rpc('agent','arx_move_base',{'delta_xy_m':[.005,0],'frame':'world','speed_m_s':.02})
report['post_base_observe']=rpc('controller','arx_observe')
report['warnings']=rpc('agent','arx_self_collision')
Path('/opt/zetta-rsr/code/rax/artifacts/env-update-v1/live-validation.json').write_text(json.dumps(report,indent=2));print('DONE',report['idle_simulation_delta'],report['gemini_wall_s'],flush=True)
