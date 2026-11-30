"""Persistent-host perception tools and optional, ablatable decision aids."""
import json
import threading
import time
import uuid
from services.controller.frontend import tool
from services.json_io import jsonable
from .geometry import CameraGeometry, localize

READ_TOOLS={'arx_frames','arx_recording','arx_pixel_to_position'}

def tools():
    frame={'type':'string'}
    camera={'type':'string','enum':['front_rgb','left_rgb','right_rgb']}
    return [tool('arx_recording','Read saved RGB/state by frame ID, sequence, or latest; optional batch, camera selection, ROI and preview. Localization uses FULL image pixels.',
        {'sequence':{'type':'integer','minimum':1},'frame_id':frame,'frame_ids':{'type':'array','items':frame,'minItems':1,'maxItems':4},
         'cameras':{'type':'array','items':camera,'minItems':1,'maxItems':3},
         'roi':{'type':'array','items':{'type':'integer'},'minItems':4,'maxItems':4},
         'preview_width':{'type':'integer','minimum':32,'maximum':1280}}),
        tool('arx_frames','List captured frames using a cursor, time range or action ID; does not advance simulation.',
        {'after_sequence':{'type':'integer','minimum':0},'limit':{'type':'integer','minimum':1,'maximum':100},
         'since_time':{'type':'number'},'until_time':{'type':'number'},'action_id':frame}),
        tool('arx_pixel_to_position','Localize visible surface pixels using saved warped depth and measured optical poses. Frame ID required; no simulation advancement.',
        {'frame_id':frame,'camera':camera,'pixels':{'type':'array','minItems':1,'maxItems':32,'items':{'type':'array','minItems':2,'maxItems':2,'items':{'type':'integer'}}},
         'radius':{'type':'integer','minimum':0,'maximum':8},'output_frame':{'type':'string','enum':['base','world']}},['frame_id','camera','pixels'])]

class Features:
    def __init__(self, backend, recording, options):
        self.backend,self.recording=backend,recording
        self.options={'decision_trace':False,'stale_guard':'off',**options}
        if self.options['stale_guard'] not in ('off','advisory','strict'):raise ValueError('Invalid stale_guard')
        self.action_id=None;self.reason='periodic';self.revision=0;self.audit_lock=threading.Lock()
        session=backend._session
        self.geometry=CameraGeometry(session,recording.root) if getattr(session,'camera_calibration',None) else None
        original_tools,original_call=backend.tools,backend.call
        backend.tools=lambda:original_tools()+tools()
        def call(name,args):
            if name in READ_TOOLS:return self.read_call(name,args)
            if name not in ('arx_move_eef','arx_gripper','arx_reset_robot_state','arx_move_base','arx.zeva'):
                if name=='arx_observe':self.reason='requested'
                result=original_call(name,args)
                if name=='arx_status':result[0]['behavior_options']=self.options
                return result
            return self.action(name,args,original_call)
        backend.call=call

    def audit(self,value):
        with self.audit_lock:
            with (self.recording.root.parent/'interaction.jsonl').open('a') as out:
                out.write(json.dumps(jsonable({'wall_time':time.time(),**value}),allow_nan=False)+'\n')

    def capture(self,observation):
        observation.update(episode_instance_id=self.recording.instance_id,
            frame_id=f'{self.recording.instance_id}:{self.recording.sequence+1}',
            sequence=self.recording.sequence+1,simulation_step=int(getattr(self.backend._session,'_steps',0)),
            scene_revision=self.revision,capture_reason=self.reason,action_id=self.action_id)
        if self.geometry:observation['camera_geometry']=self.geometry.capture(observation)
        self.reason='periodic'
        return observation

    def read_call(self,name,args):
        self.backend.validate(name,args) if hasattr(self.backend,'validate') else None
        if name=='arx_recording':return self.recording.result(**args)
        if name=='arx_frames':return self.recording.frames(**args)
        return localize(self.recording,**args)

    def respond_read(self,request):
        """Archive worker: never call Isaac or take the motion dispatcher lock."""
        params=request['params'];name=params['name'];args=params.get('arguments',{})
        try:
            value,images=self.read_call(name,args)
            result={'content':[{'type':'text','text':json.dumps(jsonable(value),allow_nan=False)},*images]}
            self.audit({'event':'archive_read','tool':name,'arguments':args,'images':len(images)})
        except Exception as exc:
            result={'isError':True,'content':[{'type':'text','text':json.dumps({'error':str(exc)})}]}
            self.audit({'event':'archive_error','tool':name,'arguments':args,'error':str(exc)})
        return {'jsonrpc':'2.0','id':request.get('id'),'result':result}

    def action(self,name,args,original_call):
        self.backend.validate(name,args) if hasattr(self.backend,'validate') else None
        if name in ('arx_move_eef','arx_gripper') and hasattr(self.backend,'require_motion'):self.backend.require_motion(args.get('arm','right'),name)
        reference=args.get('based_on_frame_id');expected=args.get('expected_scene_revision');reference_revision=None
        if reference is not None:
            ref=self.recording.by_frame(reference)
            reference_revision=ref['metadata']['scene_revision']
            if expected is None:expected=reference_revision
        stale=(expected is not None and expected!=self.revision) or (reference_revision is not None and reference_revision!=self.revision)
        if stale and self.options['stale_guard']=='strict':raise ValueError('Referenced scene revision changed; observe and reconsider')
        self.action_id=uuid.uuid4().hex
        self.reason='before_action';self.backend._session.observe();before=self.recording.read()
        event={'event':'action','action_id':self.action_id,'tool':name,'arguments':args,
               'before_frame_id':before['frame_id'],'steps_before':getattr(self.backend._session,'_steps',0)}
        if self.options['decision_trace']:event['decision_trace']=args.get('decision_trace')
        try:
            if name=='arx_reset_robot_state':self.revision+=1
            value,images=original_call(name,args)
            event['outcome']='returned'
        except Exception as exc:
            event.update(outcome='error',error=str(exc));raise
        finally:
            try:
                self.reason='after_action';self.backend._session.observe();after=self.recording.read()
                event.update(after_frame_id=after['frame_id'],steps_after=getattr(self.backend._session,'_steps',0),scene_revision=self.revision)
            finally:
                self.audit(event);self.action_id=None
        value=dict(value);value['provenance']=event
        if hasattr(self.backend,'self_collision'):value['self_collision']=self.backend.self_collision()
        if stale and self.options['stale_guard']=='advisory':value['stale_reference_advisory']='Scene changed since referenced frame; inspect the result'
        return value,images
