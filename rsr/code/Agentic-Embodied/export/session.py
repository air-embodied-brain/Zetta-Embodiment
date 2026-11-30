"""Standalone Isaac session copied and trimmed from the validated ARX backend."""

from __future__ import annotations

import json
import os
import dataclasses
from pathlib import Path

import numpy as np

from .motion import ActionProcessor, JointMapping, interpolate_commands
from .observations import RgbdObserver, camera_render_geometry, camera_reference_intrinsics
from .evaluators import PenRackProgressEvaluator, WaterPourProgressEvaluator
from .charge_phone import ChargePhoneEvaluator
from .charge_earphone import ChargeEarphoneEvaluator
from .particle_fluids import load_particle_resets, restore_particles


class ManipulationSession:
    """Own a native Isaac scene, accept 14D targets, emit RGB-D and evaluate."""

    def __init__(self, episode: str | Path, *, mapping: str | Path | None = None,
                 headless=True, initial_robot_state=None, robot_self_collision=True):
        self.root = Path(episode).resolve(strict=True)
        self.headless = bool(headless)
        self.robot_self_collision = bool(robot_self_collision)
        self.config = json.loads((self.root / "isaacsim.json").read_text())
        self._particle_resets = load_particle_resets(self.root, self.config.get("particle_fluids", []))
        self.task = json.loads((self.root / "task.yaml").read_text())
        if self.config.get("schema_version") != "arx.isaacsim.scene.v1":
            raise ValueError("unsupported Isaac scene manifest")
        self.robot_profile = None
        self.declared_initial_robot_state = None
        if (self.root / "robot_config.json").is_file():
            from .robot_config import load_robot_configuration, apply_configuration
            self.robot_profile, self.declared_initial_robot_state = load_robot_configuration(self.root, initial_robot_state)
            apply_configuration(self.config, self.task, self.robot_profile, self.declared_initial_robot_state)
        elif initial_robot_state is not None:
            raise ValueError("Robot state overrides require a migrated episode with robot_config.json")
        self.mapping = JointMapping.load(mapping or self.root / "mapping.json")
        if self.robot_profile is not None and self.mapping.joint_names != JointMapping(self.robot_profile['mapping']).joint_names:
            raise ValueError("Mapping does not match declared robot profile")
        self.start_state = np.asarray(self.task["start_state"], dtype=np.float32)
        if self.start_state.shape != (14,):
            raise ValueError("task start_state must be 14D")
        self.camera_calibration = None
        calibration_path = self.config.get("camera_calibration")
        if calibration_path:
            self.camera_calibration = json.loads((self.root / calibration_path).read_text())
        self.camera_geometry = {}
        self.world = None
        self.app = None
        self._processor = None
        self._last_command = self.start_state.copy()
        self._steps = 0
        self._closed = False
        self._hold = 0
        self._observer = None
        self._progress_evaluator = None
        self._pen_rack_view = None

    def start(self):
        if self.app is not None:
            raise RuntimeError("session already started")
        os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "Y")
        os.environ.setdefault("ISAACSIM_ACCEPT_EULA", "Y")
        gpu = self._select_gpu()
        if gpu is None and self._particle_resets:
            gpu = 0
        from isaacsim import SimulationApp
        app_config = {"headless": self.headless,
                      "renderer": "RaytracedLighting"}
        if gpu is not None:
            app_config.update(active_gpu=gpu, physics_gpu=gpu, multi_gpu=False)
        self.app = SimulationApp(app_config)
        if self._particle_resets:
            import carb
            for name in ("updateToUsd", "updateParticlesToUsd", "updateVelocitiesToUsd"):
                carb.settings.get_settings().set(f"/physics/{name}", True)
        self._build_stage()
        self._reset()
        if isinstance(self._progress_evaluator, WaterPourProgressEvaluator):
            from .spill import TableSpillTracker
            from .support import usd_support_geometry
            p=self.task['success']['parameters']
            _,polygon,z=usd_support_geometry(self.stage,p['cup_prim'],p.get('spill_support_prim','/Room/Room/desk'))
            world=self._fluid_points_in_cup_frame(p['particles_prim'],np.eye(4))
            self._spill_tracker=TableSpillTracker(len(world),polygon,z,height_tolerance=float(p.get('spill_height_tolerance_m',.012)),dwell_seconds=float(p.get('spill_dwell_seconds',.1)))
        if self.robot_self_collision:
            from .robot_collision import ContactMonitor
            self.collision_monitor = ContactMonitor(self,self.collision_manifest)
        self._observer = RgbdObserver(self)
        return self

    @staticmethod
    def _select_gpu():
        selector = os.environ.get("ARX_ISAAC_GPU") or os.environ.get("CUDA_VISIBLE_DEVICES")
        if selector is None:
            return None
        selector = selector.split(",", 1)[0].strip()
        try:
            index = int(selector)
        except ValueError:
            import subprocess
            output = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
            matches = [int(fields[0]) for line in output.splitlines()
                       if len(fields := [part.strip() for part in line.split(",", 1)]) == 2
                       and (fields[1] == selector or fields[1].endswith(selector))]
            if len(matches) != 1:
                raise ValueError(f"cannot resolve Isaac GPU selector {selector!r}")
            index = matches[0]
        if index < 0:
            raise ValueError("Isaac GPU index must be non-negative")
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        return index

    def _build_stage(self):
        from omni.usd import get_context
        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleArticulation, RigidPrim
        from pxr import Gf, UsdGeom
        stage_file = self.root / self.config.get("stage", self.config.get("usd", ""))
        if not stage_file.is_file() or not get_context().open_stage(str(stage_file)):
            raise RuntimeError(f"could not open Isaac stage: {stage_file}")
        self.stage = get_context().get_stage()
        if self.robot_profile is not None or self._particle_resets or self.robot_self_collision or self.camera_calibration is not None:
            self.stage.SetEditTarget(self.stage.GetSessionLayer())
        if self.robot_profile is not None:
            from .robot_scene import apply_initial_state
            apply_initial_state(self.stage, self.robot_profile, self.declared_initial_robot_state)
        if self._particle_resets:
            restore_particles(self.stage, self._particle_resets)
        if self.camera_calibration is not None:
            self._apply_camera_calibration(Gf, UsdGeom)
        if self.robot_self_collision:
            from .robot_collision import configure
            self.collision_manifest = configure(self)
        self.world = World(physics_dt=float(self.config.get("physics_dt", 1/300)),
                           rendering_dt=float(self.config.get("rendering_dt", 1/60)))
        if self._particle_resets:
            context = self.world.get_physics_context()
            context.enable_gpu_dynamics(True)
            context.set_broadphase_type("GPU")
        self.robot = SingleArticulation(prim_path=self.config["articulation_prim"], name="robot")
        self.world.scene.add(self.robot)
        self.task_arts = []
        for index, spec in enumerate(self.config.get("task_articulations", [])):
            art = SingleArticulation(prim_path=spec["prim_path"], name=f"task_{index}")
            self.world.scene.add(art)
            self.task_arts.append((art, spec))
        criterion = self.task["success"]
        params = criterion.get("parameters", {})
        if criterion["evaluator"] == "pen_rack_progress_v1":
            self._progress_evaluator = PenRackProgressEvaluator(params, self.config["physics_dt"])
            self._pen_rack_view = RigidPrim(
                prim_paths_expr=[params["pen_prim"]], name="pen_rack_contacts",
                contact_filter_prim_paths_expr=[[params["rack_prim"]]],
                track_contact_forces=True, max_contact_count=4096)
            self.world.scene.add(self._pen_rack_view)
        elif criterion["evaluator"] == "water_pour_progress_v1":
            self._progress_evaluator = WaterPourProgressEvaluator(params)
        if criterion['evaluator'] == 'pen_tall_cup_progress_v2':
            from robots.arx.pen_tall_cup_progress import PenTallCupProgress
            self._progress_evaluator=PenTallCupProgress(params)
            self._pen_finger_view=RigidPrim(
                prim_paths_expr=self.config['finger_prims'],name='pen_finger_contacts',
                contact_filter_prim_paths_expr=[[params['pen_prim']] for _ in self.config['finger_prims']],
                track_contact_forces=True,max_contact_count=4096)
            self.world.scene.add(self._pen_finger_view)
        if criterion['evaluator']=='charge_phone_progress_v1':
            self._progress_evaluator=ChargePhoneEvaluator(params,self.config['physics_dt'])
            filters=[params['charger_prim']]+self.config.get('finger_prims',[])+['/PlacedRobot/Bodies/left_link7','/PlacedRobot/Bodies/left_link8']
            self._charge_view=RigidPrim(prim_paths_expr=[params['phone_prim']],name='phone_contacts',contact_filter_prim_paths_expr=[filters],track_contact_forces=True,max_contact_count=4096)
            self.world.scene.add(self._charge_view)
        if criterion['evaluator']=='charge_earphone_progress_v1':
            self._progress_evaluator=ChargeEarphoneEvaluator(params,self.config['physics_dt'])
            filters=[params['charger_prim']]+self.config.get('finger_prims',[])+['/PlacedRobot/Bodies/left_link7','/PlacedRobot/Bodies/left_link8']
            self._earphone_view=RigidPrim(prim_paths_expr=[params['earphone_prim']],name='earphone_contacts',contact_filter_prim_paths_expr=[filters],track_contact_forces=True,max_contact_count=4096)
            self.world.scene.add(self._earphone_view)
        self.world.reset()
        if not self.robot.handles_initialized:
            raise RuntimeError("Isaac robot articulation failed to initialize")
        self.dof_names = tuple(self.robot.dof_names)
        self.joint_indices = []
        for names in self.mapping.joint_names:
            missing = [name for name in names if name not in self.dof_names]
            if missing:
                raise ValueError(f"Isaac articulation is missing joints: {missing}")
            self.joint_indices.append([self.dof_names.index(name) for name in names])
        self.initial_native = np.zeros(len(self.dof_names), dtype=np.float32)
        for name, value in self.config["initial_joint_positions"].items():
            self.initial_native[self.dof_names.index(name)] = value
        self._held_native = self.initial_native.copy()
        self._set_targets(self.initial_native)

    def _apply_camera_calibration(self, Gf, UsdGeom):
        optical_to_usd = np.diag([1.0, -1.0, -1.0, 1.0])
        for semantic, view in (("front_rgb", "front"), ("left_rgb", "left"), ("right_rgb", "right")):
            prim_path = self.config["camera_prims"][semantic]
            prim = self.stage.GetPrimAtPath(prim_path)
            if not prim or not prim.IsValid():
                raise ValueError(f"calibrated camera prim is missing: {prim_path}")
            camera = self.camera_calibration["cameras"][view]
            reference = camera_reference_intrinsics(self.camera_calibration, view)
            geometry = camera_render_geometry(camera, reference)
            declared = self.config.get("camera_render_geometry", {}).get(semantic)
            if declared is not None and declared != geometry:
                raise ValueError(f"converted camera geometry disagrees with calibration: {semantic}")
            self.camera_geometry[semantic] = geometry
            parent = str(prim.GetParent().GetPath()).rsplit("/", 1)[-1]
            parent = {"left_arm_link6": "left_link6", "right_arm_link6": "right_link16"}.get(parent, parent)
            if parent != camera["parent_link_normalized"]:
                raise ValueError(f"camera {prim_path} parent does not match calibration")
            extrinsic = np.asarray(camera["T_parent_from_optical_camera"], dtype=np.float64)
            if extrinsic.shape != (4, 4):
                raise ValueError(f"invalid camera extrinsic matrix: {view}")
            local = extrinsic @ optical_to_usd
            UsdGeom.Xformable(prim).MakeMatrixXform().Set(Gf.Matrix4d(local.T.tolist()))
            usd_camera = UsdGeom.Camera(prim)
            width, height = geometry["resolution"]
            K = np.asarray(geometry["K"])
            focal = 10.0
            usd_camera.CreateFocalLengthAttr().Set(focal)
            usd_camera.CreateHorizontalApertureAttr().Set(focal * width / K[0, 0])
            usd_camera.CreateVerticalApertureAttr().Set(focal * height / K[1, 1])
            usd_camera.CreateHorizontalApertureOffsetAttr().Set(0.0)
            usd_camera.CreateVerticalApertureOffsetAttr().Set(0.0)

    def _sync_auxiliary_locks(self):
        """Lock auxiliary DOFs in PhysX at their explicitly declared targets.

        Ordinary arm actions cannot change these limits. Explicit auxiliary
        retargeting changes the lock location; future motion tools must provide
        their own trajectory rather than treating this hook as a smooth move.
        """
        if self.robot_profile is None:
            return
        names=('joint_lift','joint_h_1','joint_h_2')
        indices=[self.dof_names.index(n) for n in names]
        targets=np.asarray(self._held_native)[indices]
        if np.array_equal(getattr(self,'_applied_auxiliary_locks',None),targets):
            return
        # Author only auxiliary joint limits. Bulk tensor setters also rewrite
        # unrelated continuous-joint infinities, which PhysX rejects.
        for name,target in zip(names,targets):
            path=next(p for p in self.robot_profile['robot_joints'] if p.rsplit('/',1)[-1]==name)
            prim=self.stage.GetPrimAtPath(path)
            value=float(target) if name=='joint_lift' else float(np.degrees(target))
            prim.GetAttribute('physics:lowerLimit').Set(value)
            prim.GetAttribute('physics:upperLimit').Set(value)
        self._applied_auxiliary_locks=targets.copy()

    def _set_targets(self, native):
        from isaacsim.core.utils.types import ArticulationAction
        self._sync_auxiliary_locks()
        efforts = np.zeros(len(self.dof_names), dtype=np.float32)
        # Locked lift is supported by the constraint; no gravity-compensation
        # force is needed and no auxiliary drive is used to resist contact.
        self._last_native_target = np.asarray(native).copy()
        self.robot.apply_action(ArticulationAction(joint_positions=np.asarray(native), joint_efforts=efforts))

    def reset_robot_state(self):
        """Restore the declared robot state, leaving task objects and episode counters intact.

        This is an explicit simulation reset, not a collision-free motion trajectory.
        Session startup also invokes it before any task action.
        """
        self._require_started()
        self._held_native = self.initial_native.copy()
        self._applied_auxiliary_locks = None
        if self.declared_initial_robot_state is not None:
            pose = self.declared_initial_robot_state['robot_pose']
            self.robot.set_world_pose(position=np.asarray(pose['position_m']),
                                      orientation=np.asarray(pose['quaternion_wxyz']))
            self.robot.set_linear_velocity(np.zeros(3))
            self.robot.set_angular_velocity(np.zeros(3))
        self.robot.set_joint_positions(self.initial_native.copy())
        self.robot.set_joint_velocities(np.zeros_like(self.initial_native))
        self._set_targets(self.initial_native)
        self._processor = ActionProcessor(self.task.get('control', {}), self.start_state)
        self._last_command = self.start_state.copy()
        self.world.render()
        return {'robot_profile_id': self.config.get('robot_profile_id'),
                'initial_robot_state': self.declared_initial_robot_state,
                'steps': self._steps, 'task_objects_reset': False,
                'auxiliary_policy': 'lift and head hold declared targets; only explicit auxiliary commands change them'}

    def set_auxiliary_targets(self, *, lift_height_m=None, head_pose_rad=None):
        """Trusted hook for future move_lift/look_at tools; ordinary arm commands never call it.

        Updates held targets; subsequent simulation steps drive towards them.
        This does not change the declared starting state restored by reset_robot_state.
        """
        self._require_started()
        if self.robot_profile is None:raise ValueError('Auxiliary target API requires a robot profile')
        from .robot_config import resolve_initial_state
        override={}
        if lift_height_m is not None:override['lift_height_m']=lift_height_m
        if head_pose_rad is not None:override['head_pose_rad']=head_pose_rad
        state=resolve_initial_state(self.robot_profile,override)
        if lift_height_m is not None:self._held_native[self.dof_names.index('joint_lift')]=state['lift_height_m']
        if head_pose_rad is not None:
            for n,v in zip(('joint_h_1','joint_h_2'),state['head_pose_rad']):self._held_native[self.dof_names.index(n)]=v
        target = self._last_native_target.copy()
        for n in ('joint_lift','joint_h_1','joint_h_2'):target[self.dof_names.index(n)] = self._held_native[self.dof_names.index(n)]
        self._set_targets(target)
        return {n:float(self._held_native[self.dof_names.index(n)]) for n in ('joint_lift','joint_h_1','joint_h_2')}

    def _reset(self):
        self.world.reset()
        for art, spec in self.task_arts:
            names = tuple(art.dof_names)
            positions = spec["initial_joint_positions"]
            if set(names) != set(positions):
                raise ValueError(f"task articulation reset must specify all DOFs: {names}")
            expected = np.asarray([positions[name] for name in names], dtype=np.float32)
            art.set_world_pose(position=np.asarray(spec["position"]),
                              orientation=np.asarray(spec["quaternion_wxyz"]))
            art.set_linear_velocity(np.zeros(3)); art.set_angular_velocity(np.zeros(3))
            art.set_joint_positions(expected); art.set_joint_velocities(np.zeros_like(expected))
            np.testing.assert_allclose(art.get_joint_positions(), expected, rtol=0, atol=1e-6)
        self.reset_robot_state()
        if self._particle_resets:
            restore_particles(self.stage, self._particle_resets)
        if self.task_arts:
            self.world.step(render=False)
            for art, spec in self.task_arts:
                names = tuple(art.dof_names)
                expected = np.asarray([spec["initial_joint_positions"][name] for name in names], dtype=np.float32)
                art.set_world_pose(position=np.asarray(spec["position"]), orientation=np.asarray(spec["quaternion_wxyz"]))
                art.set_linear_velocity(np.zeros(3)); art.set_angular_velocity(np.zeros(3))
                art.set_joint_positions(expected); art.set_joint_velocities(np.zeros_like(expected))
            self.reset_robot_state()
            settle_steps = max(1, int(np.ceil(float(self.config.get("reset_settle_seconds", .25)) / float(self.config["physics_dt"]))))
            for _ in range(settle_steps):
                self.world.step(render=False)
            self.reset_robot_state()
        self.world.render()
        self._processor = ActionProcessor(self.task.get("control", {}), self.start_state)
        self._last_command = self.start_state.copy()
        self._steps = 0
        self._hold = 0
        params = self.task["success"].get("parameters", {})
        if isinstance(self._progress_evaluator, ChargeEarphoneEvaluator):
            self._progress_evaluator.reset(float(self._earphone_view.get_world_poses()[0][0,2]))
        if isinstance(self._progress_evaluator, ChargePhoneEvaluator):
            self._progress_evaluator.reset(float(self._charge_view.get_world_poses()[0][0,2]))
        if self.task['success']['evaluator']=='pen_tall_cup_progress_v2':
            self._progress_evaluator.reset(float(self._prim_position(params['pen_prim'])[2]))
        if isinstance(self._progress_evaluator, PenRackProgressEvaluator):
            self._progress_evaluator.reset(self._prim_position(params["pen_prim"])[2])
        elif isinstance(self._progress_evaluator, WaterPourProgressEvaluator):
            self._progress_evaluator.reset(self._prim_position(params["kettle_prim"])[2],
                                           self._prim_position(params["cup_prim"])[2])

    def observe(self):
        self._require_started()
        return self._observer.capture()

    def parameterization_contract(self):
        """Return this episode's allowed parameterization contract."""
        from .parameterize import load_contract
        return load_contract(self.root)

    def step(self, action, *, observe=True):
        self._require_started()
        if self._closed:
            raise RuntimeError("session is closed")
        target, diagnostic = self._processor.process(action)
        commands = interpolate_commands(self._last_command, target,
                                        int(self.config.get("commands_per_action", 4)))
        for command in commands:
            self._apply_command(command)
        self._last_command = target.copy()
        self._steps += 1
        evaluation = self.evaluate()
        # A scored task failure is evidence, not a control/lifecycle command.
        # Keep stepping so Robo can recover, inspect, or choose its own reset.
        terminated = False  # Scoring never controls robot execution or leaks completion.
        limit = self.task.get("max_steps")
        truncated = limit is not None and self._steps >= int(limit) and not terminated
        info = {"processed_action": target.copy(), "filter": diagnostic.__dict__,
                "terminated": terminated, "truncated": truncated,
                "failure_terminates_episode": False, "evaluation": evaluation}
        observation = self.observe() if observe else None
        return observation, float(bool(evaluation and evaluation["success"])), terminated, truncated, info

    def _apply_command(self, command):
        native = self._held_native.copy()
        for channel, indices in enumerate(self.joint_indices):
            if not indices:
                continue
            value = float(command[channel])
            if channel in (6, 13):
                value = self.mapping.hardware_gripper_to_finger(channel, value, tolerance=.1)
                signs = self.config.get("finger_joint_signs")
                if signs is not None:
                    native[indices] = value * np.asarray(signs[0 if channel == 6 else 1])
                    continue
            native[indices] = value
        self._set_targets(native)
        for _ in range(int(self.config.get("physics_steps_per_command", 10))):
            self.world.step(render=False)
            if self._progress_evaluator is not None:
                self._evaluate_progress(update_hold=True)

    def evaluate(self):
        self._require_started()
        criterion = self.task["success"]
        evaluator = criterion["evaluator"]
        if evaluator == "unscored":
            return {"evaluator": evaluator, "success": False, "progress": 0.0}
        if evaluator in ("pen_rack_progress_v1", "pen_tall_cup_progress_v2", "water_pour_progress_v1", "charge_phone_progress_v1", "charge_earphone_progress_v1"):
            return {"evaluator": evaluator,
                    **dataclasses.asdict(self._evaluate_progress(update_hold=False))}
        if evaluator not in ("articulation_joint_and_support_v1", "articulation_joint_and_support_v2"):
            raise ValueError(f"standalone evaluator not implemented: {evaluator}")
        params = criterion["parameters"]
        match = next(((art, spec) for art, spec in self.task_arts
                      if spec["prim_path"] == params["articulation_prim"]), None)
        if match is None:
            raise RuntimeError("success evaluator requires the configured task articulation")
        art, _ = match
        names = tuple(art.dof_names)
        angle = float(np.asarray(art.get_joint_positions())[names.index(params["joint_name"])])
        if evaluator == "articulation_joint_and_support_v2":
            from scipy.spatial.transform import Rotation
            from .support import usd_support_geometry, support_test
            if params['target_prim'] != params['articulation_prim']:
                raise ValueError('Support v2 requires the measured target articulation root')
            if not hasattr(self, '_laptop_support_geometry'):
                self._laptop_support_geometry = usd_support_geometry(self.stage, params['target_prim'], params['support_prim'])
            corners, footprint, surface_z = self._laptop_support_geometry
            position, quaternion = art.get_world_pose() # measured PhysX root, not authored USD pose
            quaternion = np.asarray(quaternion)
            rotation = Rotation.from_quat(quaternion[[1,2,3,0]]).as_matrix()
            measured_corners = corners @ rotation.T + np.asarray(position)
            support_result = support_test(measured_corners, footprint, surface_z,
                max_gap_m=float(params.get('support_max_gap_m', .01)),
                max_penetration_m=float(params.get('support_max_penetration_m', .005)),
                min_overlap_fraction=float(params.get('support_min_overlap_fraction', .5)))
            success = abs(angle) < float(params['max_abs_joint_rad']) and support_result['on_support']
            return {'evaluator':evaluator,'success':bool(success),'progress':float(success),
                    'joint_angle_rad':angle,**support_result}
        target = self._prim_position(params["target_prim"])
        support = self._prim_position(params["support_prim"])
        on_support = (target[2] >= support[2] + float(params["support_min_offset_m"])
                      and target[2] <= support[2] + float(params["support_max_offset_m"])
                      and np.linalg.norm(target[:2] - support[:2]) <= float(params["support_xy_tolerance_m"]))
        success = abs(angle) < float(params["max_abs_joint_rad"]) and on_support
        return {"evaluator": evaluator, "success": bool(success), "progress": float(success),
                "joint_angle_rad": angle, "on_support": bool(on_support)}

    def _evaluate_progress(self, *, update_hold):
        """Isaac bindings extracted from the existing environment evaluator."""
        params = self.task["success"]["parameters"]
        if self.task['success']['evaluator']=='pen_tall_cup_progress_v2':
            from scripts.characterization.stage_records import offset,relative
            state=self._progress_evaluator
            pen=self._world_matrix(self.stage.GetPrimAtPath(params['pen_prim']),'pen').T
            rack=self._world_matrix(self.stage.GetPrimAtPath(params['rack_prim']),'rack').T
            cup=rack @ offset(state.spec.cup_origin_m)
            fingers=[self._prim_position(path) for path in self.config['finger_prims']]
            forces=np.asarray(self._pen_finger_view.get_contact_force_matrix(dt=float(self.config['physics_dt'])))
            touched=np.linalg.norm(forces,axis=-1).reshape(2,-1).max(axis=1)>1e-5
            contacts=tuple(bool(value) for value in touched)
            return state.evaluate(pen,relative(cup,pen),fingers,contacts,
                                  float(self.world.current_time),update=update_hold)
        if isinstance(self._progress_evaluator, ChargeEarphoneEvaluator):
            from .charge_earphone import measure
            return measure(self,update_hold)
        if isinstance(self._progress_evaluator, ChargePhoneEvaluator):
            from .charge_phone import measure
            return measure(self,update_hold)
        if isinstance(self._progress_evaluator, PenRackProgressEvaluator):
            # Detailed counts count contact points; the force matrix aggregates
            # each pen/rack pair and cannot express the two-point criterion.
            data = self._pen_rack_view.get_contact_force_data(dt=float(self.config["physics_dt"]))
            contacts = int(np.asarray(data[4]).sum())
            velocity = np.asarray(self._pen_rack_view.get_velocities())[0]
            return self._progress_evaluator.evaluate(
                pen_z=float(self._prim_position(params["pen_prim"])[2]),
                rack_contact_points=contacts,
                linear_speed=float(np.linalg.norm(velocity[:3])),
                angular_speed=float(np.linalg.norm(velocity[3:])),
                update_hold=update_hold)
        cup_matrix = self._world_matrix(self.stage.GetPrimAtPath(params["cup_prim"]), "cup")
        cup_up = cup_matrix[2, :3].copy()
        cup_up /= max(float(np.linalg.norm(cup_up)), 1e-12)
        upright_limit = np.cos(np.deg2rad(float(params["cup_upright_tolerance_deg"])))
        points = self._fluid_points_in_cup_frame(params["particles_prim"], cup_matrix)
        tracker=getattr(self,'_spill_tracker',None)
        if tracker is not None and update_hold:
            world=(np.c_[points,np.ones(len(points))]@cup_matrix)[:,:3]
            tracker.update(world,self._progress_evaluator.cup_mask(points),float(self.config['physics_dt']))
        return self._progress_evaluator.evaluate(
            spilled_fraction=tracker.fraction if tracker is not None else 0.0,
            kettle_z=float(self._prim_position(params["kettle_prim"])[2]),
            cup_z=float(cup_matrix[3, 2]),
            fluid_fraction=self._progress_evaluator.fluid_fraction_in_cup(points),
            cup_upright=bool(cup_up[2] >= upright_limit))

    def _world_matrix(self, prim, label):
        if not prim or not prim.IsValid():
            raise RuntimeError(f"configured Isaac {label} prim is missing")
        from pxr import UsdGeom
        return np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0),
                          dtype=np.float64)

    def _fluid_points_in_cup_frame(self, particles_path, cup_world):
        from pxr import UsdGeom
        prim = self.stage.GetPrimAtPath(particles_path)
        if not prim or not prim.IsValid():
            raise RuntimeError(f"configured fluid particle prim is missing: {particles_path}")
        if prim.IsA(UsdGeom.PointInstancer):
            points = UsdGeom.PointInstancer(prim).GetPositionsAttr().Get()
        elif prim.IsA(UsdGeom.Points):
            points = UsdGeom.Points(prim).GetPointsAttr().Get()
        else:
            raise RuntimeError(f"fluid prim must be PointInstancer or Points: {particles_path}")
        if points is None or len(points) == 0:
            return np.empty((0, 3), dtype=np.float64)
        particle_world = self._world_matrix(prim, "fluid particles")
        homogeneous = np.concatenate((np.asarray(points, dtype=np.float64),
                                      np.ones((len(points), 1))), axis=1)
        return (homogeneous @ particle_world @ np.linalg.inv(cup_world))[:, :3]

    def _prim_position(self, path):
        from pxr import UsdGeom
        prim = self.stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            raise RuntimeError(f"configured Isaac prim is missing: {path}")
        matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0)
        return np.asarray(matrix.ExtractTranslation(), dtype=np.float64)

    def _require_started(self):
        if self.app is None or self.world is None:
            raise RuntimeError("call start() before using the session")

    def close(self):
        if self._observer is not None:
            self._observer.close()
        if self.world is not None:
            self.world.stop()
            self.world = None
        if self.app is not None:
            app, self.app = self.app, None
            app.close()
        self._closed = True

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        self.close()
