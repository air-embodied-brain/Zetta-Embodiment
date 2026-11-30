"""Role-scoped MCP boundary. Role is selected by the listening socket, not JSON."""
import json
from services.controller.frontend import Frontend

CONTROLLER_TOOLS=frozenset({'status','arx_status','arx_observe','arx_frames','arx_recording',
    'arx_pixel_to_position','arx_move_eef','arx_move_base','arx_gripper','arx_hold','gemini_generate','arx.zeva'})
PRIVATE_KEYS=frozenset({'evaluation','criteria','success','failure','progress','reward',
    'terminated','truncated','failure_terminates_episode','self_collision','collision_manifest',
    'end_scene','end_state','snapshot','episode','declared_initial_robot_state','task_object_prims'})

def public_payload(value):
    if isinstance(value,dict):return {k:public_payload(v) for k,v in value.items() if k not in PRIVATE_KEYS}
    if isinstance(value,list):return [public_payload(v) for v in value]
    return value

class ScopedFrontend:
    def __init__(self,frontend,role):
        if role not in ('agent','controller','assistance'):raise ValueError('Invalid access scope')
        self.frontend=frontend;self.role=role
    def allowed(self,name):
        if self.role=='agent':return True
        if self.role=='assistance':return name in CONTROLLER_TOOLS|{'arx_move_base','arx_self_collision'}
        return name in CONTROLLER_TOOLS
    def respond(self,line):
        try:r=json.loads(line)
        except (ValueError,UnicodeError):return self.frontend._respond(line)
        if r.get('method')=='tools/call' and not self.allowed(r.get('params',{}).get('name')):
            return {'jsonrpc':'2.0','id':r.get('id'),'result':{'isError':True,'content':[{'type':'text','text':json.dumps({'error':{'type':'PermissionError','reason':'Tool unavailable in '+self.role+' scope'}})}]}}
        return self.filter_reply(self.frontend._respond(line),r)
    def filter_reply(self,result,r):
        if not result or self.role=='agent':return result
        if r.get('method')=='tools/list' and 'result' in result:
            result['result']['tools']=[dict(t) for t in result['result']['tools'] if self.allowed(t['name'])]
            for t in result['result']['tools']:
                if t['name']=='arx_status':t['description']='Read execution status and simulation mode without private task evaluation.'
        # Model output is observation-derived user content, not simulator truth.
        if r.get('params',{}).get('name')=='gemini_generate':return result
        for block in result.get('result',{}).get('content',[]):
            if block.get('type')=='text':
                try:
                    value=json.loads(block['text'])
                    collision=value.get('self_collision') if isinstance(value,dict) else None
                    value=public_payload(value)
                    if self.role=='assistance' and collision is not None:value['self_collision']=collision
                    block['text']=json.dumps(value,allow_nan=False)
                except (ValueError,TypeError):pass
        return result
