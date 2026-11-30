"""MCP adapter for the standalone ARX Isaac Sim manipulation interface."""
from __future__ import annotations

import base64
import importlib
import json
from pathlib import Path

import cv2
import numpy as np


def _schema(properties=None, required=()):
    return {'type': 'object', 'properties': properties or {}, 'required': list(required),
            'additionalProperties': False}


class ArxBackend:
    """Own one export.ManipulationSession and expose bounded high-level tools."""
    mutating = frozenset({'arx_move_eef', 'arx_gripper', 'arx_hold', 'arx_reset_robot_state', 'arx_move_base', 'arx.zeva'})

    def __init__(self, config, *, session=None, tools=None):
        self.config = config
        options = config.backend_options
        self.episode = Path(options.get('episode', '')).expanduser().resolve()
        if not self.episode.is_dir():
            raise ValueError('ARX backend_options.episode must be an existing episode directory')
        self._session = session
        self._tools = tools
        self._started = False
        self._closed = False
        self._zeva = None
        self.zeva_idle = lambda: None

    def _load(self):
        if self._session is not None:
            return
        package = self.config.backend_options.get('export_path')
        if package:
            import sys
            path = str(Path(package).resolve().parent)
            if path not in sys.path:
                sys.path.insert(0, path)
        export = importlib.import_module('export')
        kwargs = {'headless': bool(self.config.backend_options.get('headless', True)), 'robot_self_collision':bool(self.config.backend_options.get('robot_self_collision',True))}
        mapping = self.config.backend_options.get('mapping')
        if mapping:
            kwargs['mapping'] = mapping
        if 'initial_robot_state' in self.config.backend_options:
            kwargs['initial_robot_state'] = self.config.backend_options['initial_robot_state']
        self._session = export.ManipulationSession(str(self.episode), **kwargs)
        # Bound after start(): from_session reads the live articulation pose.

    def start(self):
        if self._closed:
            raise RuntimeError('ARX backend is closed')
        if self._started:
            raise RuntimeError('ARX session already started')
        self._load()
        if 'episode_step_limit' in self.config.backend_options:
            limit=self.config.backend_options['episode_step_limit']
            if limit is not None and (type(limit) is not int or limit<=0):
                raise ValueError('episode_step_limit must be null or a positive integer')
            # Host exploration limit is independent of immutable native rollout
            # budgets. Per-tool limits still bound each individual motion call.
            self._session.task['max_steps']=limit
        self._session.start()
        work = self.config.backend_options.get('robo_work', {})
        if work.get('last_end_scene'):
            from .end_state import restore
            restore(self._session, work['last_end_scene'])
        if work.get('kind') == 'reset':
            from .reset_evaluator import validate, evaluate
            target = validate(work['target'])
            self._session._progress_evaluator = None
            self._session.evaluate = lambda: evaluate(self._session, target)
        if self._tools is None:
            export = importlib.import_module('export')
            self._tools = export.ManipulationTools.from_session(self._session)
            from .arms import left_tools
            self._left_tools = left_tools(self._session)
        from .state import RobotStateReader
        self._state_reader = RobotStateReader(self._session)
        original_observe = self._session.observe
        def observe_with_state():
            observation = dict(original_observe())
            observation['robot_state'] = self.robot_state()
            return observation
        self._session.observe = observe_with_state
        self._started = True
        return self

    def tools(self):
        number3 = {'type': 'array', 'items': {'type': 'number'}, 'minItems': 3, 'maxItems': 3}
        result = [
            {'name':'arx_self_collision','description':'Agent-only nonterminal robot self-contact warnings; inspect and avoid contact.', 'inputSchema':_schema()},
            {'name':'arx_move_base','description':'Bounded planar base translation/yaw. Moves robot only; observe current scene afterward. Idealized platform constraint, not wheel traction simulation.', 'inputSchema':_schema({'delta_xy_m':{'type':'array','items':{'type':'number'},'minItems':2,'maxItems':2},'yaw_rad':{'type':'number','minimum':-.35,'maximum':.35},'frame':{'type':'string','enum':['base','world']},'speed_m_s':{'type':'number','minimum':.001,'maximum':.1}},['delta_xy_m'])},
            {'name': 'arx_reset_robot_state', 'description': 'Explicitly restore the declared robot starting state (profile defaults plus overrides). Teleports the robot; does not reset task objects, evaluator or step count.', 'inputSchema': _schema()},
            {'name': 'arx_status', 'description': 'Read ARX episode, step, task and evaluation state.', 'inputSchema': _schema()},
            {'name': 'arx_observe', 'description': 'Capture RGB images, depth summaries and measured robot state (lift, wrist EEF and head poses); use arx_pixel_to_position on the returned frame_id.', 'inputSchema': _schema()},
            {'name': 'arx_move_eef', 'description': 'Move the selected end effector (default right) by a bounded translation and rotation.',
             'inputSchema': _schema({'arm': {'type':'string','enum':['left','right']}, 'based_on_frame_id': {'type':'string'}, 'expected_scene_revision': {'type':'integer','minimum':0}, 'decision_trace': {'type':'string','maxLength':4000}, 'delta_xyz_m': number3, 'delta_rotvec_rad': number3,
                                     'frame': {'type': 'string', 'enum': ['base', 'world', 'tool']},
                                     'speed_m_s': {'type': 'number', 'minimum': 0.0001, 'maximum': 0.1},
                                     'close_gripper': {'type': 'boolean'}}, ['delta_xyz_m'])},
            {'name': 'arx_gripper', 'description': 'Set the normalized selected gripper (default right) opening.',
             'inputSchema': _schema({'arm': {'type':'string','enum':['left','right']}, 'based_on_frame_id': {'type':'string'}, 'expected_scene_revision': {'type':'integer','minimum':0}, 'decision_trace': {'type':'string','maxLength':4000}, 'opening': {'type': 'number', 'minimum': 0, 'maximum': 1}}, ['opening'])},
            {'name': 'arx_evaluate', 'description': 'Return the configured task evaluator result.', 'inputSchema': _schema()},
            {'name': 'arx_hold', 'description': 'Hold the current command without advancing the task.', 'inputSchema': _schema()},
        ]
        if self.config.backend_options.get('zeva'):
            result.append({'name': 'arx.zeva', 'description': 'Infer fresh Zeva actions from the current observations and execute the configured prefix for each requested chunk.',
                           'inputSchema': _schema({'max_chunks': {'type': 'integer', 'minimum': 1, 'maximum': 4}}, ['max_chunks'])})
        result.append({'name':'arx_save_end_scene','description':'Save measured end-state on H20 for Env handoff; no motion.', 'inputSchema':_schema()})
        if self.config.backend_options.get('robo_work'):
            result=[t for t in result if t['name']!='arx_reset_robot_state']
        return result


    def robot_state(self):
        try:
            return self._state_reader.snapshot()
        except Exception as exc:
            return {'schema': 'arx.robot_state.v1', 'available': False, 'reason': str(exc)}

    def validate(self, name, arguments):
        schemas = {tool['name']: tool['inputSchema'] for tool in self.tools()}
        if name not in schemas:
            raise ValueError(f'unknown ARX tool {name}')
        if not isinstance(arguments, dict):
            raise ValueError('Arguments must be an object')
        schema = schemas[name]
        if set(arguments) - set(schema['properties']):
            raise ValueError('Unknown tool arguments')
        if set(schema['required']) - set(arguments):
            raise ValueError('Missing required arguments')
        from jsonschema import Draft202012Validator
        errors = list(Draft202012Validator(schema).iter_errors(arguments))
        if errors: raise ValueError(errors[0].message)
        def finite(value):
            if isinstance(value,float) and not np.isfinite(value):raise ValueError('Arguments must be finite')
            if isinstance(value,(list,tuple)):
                for item in value:finite(item)
            elif isinstance(value,dict):
                for item in value.values():finite(item)
        finite(arguments)

    @staticmethod
    def _png(array):
        array = np.asarray(array)
        if array.dtype != np.uint8:
            raise ValueError('ARX RGB observation must be uint8')
        ok, encoded = cv2.imencode('.png', cv2.cvtColor(array[..., :3], cv2.COLOR_RGB2BGR))
        if not ok:
            raise RuntimeError('could not encode ARX RGB observation')
        return {'type': 'image', 'mimeType': 'image/png', 'data': base64.b64encode(encoded).decode()}

    def _require(self):
        if not self._started or self._closed:
            raise RuntimeError('ARX session is not started')

    def _status(self):
        task = getattr(self._session, 'task', {})
        evaluation = self._session.evaluate()
        return {'robot': 'arx_isaacsim', 'episode': str(self.episode),
                'task': task.get('name') if isinstance(task, dict) else None,
                'steps': int(getattr(self._session, '_steps', 0)),
                'max_steps': task.get('max_steps'),
                'remaining_steps': None if task.get('max_steps') is None else max(0,task['max_steps']-int(getattr(self._session,'_steps',0))),
                'step_budget_mode': 'unlimited' if task.get('max_steps') is None else 'finite',
                'arm_locks': task.get('control',{}),
                'robot_profile_id': getattr(self._session,'config',{}).get('robot_profile_id'),
                'declared_initial_robot_state': getattr(self._session,'declared_initial_robot_state',None),
                'evaluation': evaluation, 'closed': self._closed,
                'simulation_mode':self.config.backend_options.get('simulation_mode','on_demand'),
                'self_collision':self.self_collision()}

    def self_collision(self):
        monitor=getattr(self._session,'collision_monitor',None)
        return monitor.snapshot() if monitor else {'enabled':False,'event_count':0,'recent':[]}

    def call(self, name, arguments):
        self._require()
        self.validate(name, arguments)
        if self._zeva and name in self.mutating and name != 'arx.zeva':
            self._zeva.clear()
        if name == 'arx.zeva':
            if self._zeva is None:
                export = importlib.import_module('export.zeva')
                self._zeva = export.ZevaTools(self._session, self.config.backend_options['zeva'],
                                             output=self.config.root/'agent-workspace/output/zeva')
            self._zeva.idle = self.zeva_idle
            return self._zeva.execute(arguments['max_chunks']), []
        if name == 'arx_self_collision':return {'self_collision':self.self_collision()}, []
        if name == 'arx_move_base':
            from .base import move
            value=move(self._session,**arguments)
            export=importlib.import_module('export')
            self._tools=export.ManipulationTools.from_session(self._session)
            from .arms import left_tools
            self._left_tools=left_tools(self._session)
            return value, []
        if name == 'arx_save_end_scene':
            from .end_state import save
            import uuid
            path = self.config.root/'agent-workspace/output'/('end-scene-'+uuid.uuid4().hex+'.json')
            return save(self._session,path), []
        if name == 'arx_reset_robot_state':
            value = self._session.reset_robot_state()
            export = importlib.import_module('export')
            self._tools = export.ManipulationTools.from_session(self._session)
            from .arms import left_tools
            self._left_tools = left_tools(self._session)
            return value, []
        if name == 'arx_status':
            return self._status(), []
        if name == 'arx_evaluate':
            return self._session.evaluate(), []
        if name == 'arx_observe':
            observation = self._session.observe()
            if 'robot_state' not in observation:
                observation['robot_state'] = self.robot_state()
            images = [self._png(observation['rgb'][key]) for key in sorted(observation.get('rgb', {}))]
            value = {key: value for key, value in observation.items() if key not in ('rgb', 'depth_m')}
            value['rgb_cameras'] = sorted(observation.get('rgb', {}))
            value['depth_m'] = {}
            for key, depth in observation.get('depth_m', {}).items():
                array = np.asarray(depth)
                valid = array[np.isfinite(array) & (array > 0)]
                value['depth_m'][key] = {'shape': list(array.shape), 'dtype': str(array.dtype),
                                        'valid_pixels': int(valid.size),
                                        'min': float(valid.min()) if valid.size else None,
                                        'max': float(valid.max()) if valid.size else None}
            value['self_collision']=self.self_collision()
            return value, images
        if name in ('arx_move_eef','arx_gripper'):
            self.require_motion(arguments.get('arm','right'), name)
        if name == 'arx_move_eef':
            args = dict(arguments)
            arm = args.pop('arm','right')
            for key in ('based_on_frame_id','expected_scene_revision','decision_trace'):args.pop(key,None)
            result = (self._left_tools if arm=='left' else self._tools).move_eef(**args)
            return result, []
        if name == 'arx_gripper':
            before = getattr(self._session, '_steps', None)
            selected = self._left_tools if arguments.get('arm','right')=='left' else self._tools
            result = dict(selected.set_gripper(float(arguments['opening'])))
            after = getattr(self._session, '_steps', None)
            if before is not None and after is not None:
                result['actions'] = int(after - before)
            return result, []
        if name == 'arx_hold':
            return {'held': True, 'steps': int(getattr(self._session, '_steps', 0))}, []
        raise ValueError(f'unknown ARX tool {name}')

    def require_motion(self, arm, name):
        task=getattr(self._session,'task',{})
        limit=task.get('max_steps')
        if limit is not None and getattr(self._session,'_steps',0)>=limit:
            raise ValueError('Episode step budget exhausted; observe and report, do not move')
        control=task.get('control',{})
        if control.get('lock_'+arm+'_arm') or (name=='arx_gripper' and control.get('lock_'+arm+'_gripper')):
            raise ValueError('Selected arm/gripper is locked by episode configuration')

    def status(self):
        if not self._started:
            return {'robot': 'arx_isaacsim', 'episode': str(self.episode), 'started': False}
        return {**self._status(), 'started': True}

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._zeva is not None:
            self._zeva.close()
        if self._session is not None:
            self._session.close()
