"""Isaac Sim implementation of the private ARX environment boundary.

The module intentionally imports Isaac Sim lazily.  Importing Zetta, running
MuJoCo campaigns, and unit testing the gateway therefore do not require Kit.
The scene directory is expected to contain ``isaacsim.json`` describing the
USD stage and prim mappings; the JSON schema is documented by the converter.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
import dataclasses
from typing import Any, Mapping

import numpy as np

from robots.arx.control import ActionProcessor, as_action, interpolate_commands
from robots.arx.contracts import ARX_CAMERA_NAMES, load_task_manifest
from robots.arx.isaacsim_scene import load_isaac_scene
from robots.arx.mujoco_mapping import MujocoMapping
from robots.arx.gateway.backend import PrivilegedObservation


def camera_warp_maps(camera: Mapping[str, Any], reference: Mapping[str, Any],
                     output_size: tuple[int, int] = (320, 240),
                     render_K=None) -> tuple[np.ndarray, np.ndarray]:
    """Build recorded-pixel -> pinhole-reference maps for cv2.remap."""
    width, height = output_size
    K = np.asarray(reference["K"], dtype=np.float64)
    A = np.asarray(camera["recorded_rgb_geometry"]["recorded_pixel_from_reference_pixel"], dtype=np.float64)
    if K.shape != (3, 3) or A.shape != (3, 3):
        raise ValueError("camera calibration K and A must be 3x3 matrices")
    yy, xx = np.mgrid[:height, :width]
    recorded_width, recorded_height = camera["recorded_rgb_geometry"].get("recorded_size", [640, 480])
    recorded = np.stack([xx.ravel() * recorded_width / width,
                         yy.ravel() * recorded_height / height, np.ones(xx.size)], axis=1)
    reference_h = recorded @ np.linalg.inv(A).T
    reference_pixels = reference_h[:, :2] / reference_h[:, 2:3]
    x = (reference_pixels[:, 0] - K[0, 2]) / K[0, 0]
    y = (reference_pixels[:, 1] - K[1, 2]) / K[1, 1]
    r2 = x*x + y*y
    k1, k2, p1, p2, k3 = reference["distortion_coefficients"]
    radial = 1 + k1*r2 + k2*r2*r2 + k3*r2*r2*r2
    # inverse-Brown deprojection maps distorted normalized coordinates to rays.
    ray_x = x*radial + 2*p1*x*y + p2*(r2 + 2*x*x)
    ray_y = y*radial + 2*p2*x*y + p1*(r2 + 2*y*y)
    projection = K if render_K is None else np.asarray(render_K, dtype=np.float64)
    map_x = (ray_x*projection[0, 0] + projection[0, 2]).reshape(height, width).astype(np.float32)
    map_y = (ray_y*projection[1, 1] + projection[1, 2]).reshape(height, width).astype(np.float32)
    return map_x, map_y


def camera_reference_intrinsics(calibration, view):
    camera = calibration["cameras"][view]
    binding = camera["recorded_rgb_geometry"].get("reference_intrinsics")
    if binding == f"cameras.{view}.reference_rgb_intrinsics":
        return camera["reference_rgb_intrinsics"]
    return calibration["shared_reference_rgb_intrinsics"]


def camera_render_geometry(camera, reference):
    """Choose a centered square-pixel pinhole raster covering all recorded rays."""
    recorded_size = tuple(camera["recorded_rgb_geometry"].get("recorded_size", [640, 480]))
    x, y = camera_warp_maps(camera, reference, recorded_size, np.eye(3))
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("camera calibration generates nonfinite rays")
    focal = max(float(reference["K"][0][0]), float(reference["K"][1][1]))
    # Two source pixels of guard coverage keep bilinear sampling in bounds.
    half_width = int(np.ceil(float(np.abs(x).max()) * focal)) + 2
    half_height = int(np.ceil(float(np.abs(y).max()) * focal)) + 2
    return {"resolution": [2 * half_width, 2 * half_height],
            "K": [[focal, 0, half_width], [0, focal, half_height], [0, 0, 1]]}


class ArxIsaacSimEnv:
    """Adapter with the same reset/step observation contract as MuJoCo.

    Isaac Sim is optional.  A useful error is raised at construction when the
    selected worker does not provide the supported Isaac Sim Python runtime.
    Native articulation and camera setup lives behind ``isaacsim.json`` so no
    Isaac-specific values leak into the gateway protocol.
    """

    def __init__(self, *, prepared_scene_bundle: str, mapping_path: str,
                 task_manifest: str, camera_names: Mapping[str, str] | None = None,
                 policy_hz: float | None = None, command_hz: float = 60.0,
                 **_: Any) -> None:
        # Gateway workers are launched as non-interactive subprocesses;
        # prevent Isaac Sim's first-import EULA prompt from blocking them.
        import os
        os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "Y")
        os.environ.setdefault("ISAACSIM_ACCEPT_EULA", "Y")
        from robots.arx.isaacsim_gpu import consume_isaac_gpu_selection
        selected_gpu = consume_isaac_gpu_selection()
        try:
            from isaacsim import SimulationApp  # type: ignore
            import omni  # noqa: F401  # type: ignore
        except BaseException as exc:
            raise RuntimeError(
                "Isaac Sim backend requires the Isaac Sim Python runtime; "
                "use ARX_PYTHON=/path/to/isaacsim/python"
            ) from exc
        self.root = Path(prepared_scene_bundle).resolve(strict=True)
        self.config = load_isaac_scene(self.root / "isaacsim.json")
        from robots.arx.particle_fluids import load_particle_resets
        self._particle_resets = load_particle_resets(self.root, self.config.get("particle_fluids", []))
        calibration_path = self.root / "calibration/lift_camera_baseline_v1.json"
        configured_calibration = self.config.get("camera_calibration")
        if configured_calibration:
            calibration_path = self.root / configured_calibration
        if calibration_path.is_file():
            self._camera_calibration = json.loads(calibration_path.read_text())
        else:
            self._camera_calibration = None
        if policy_hz is not None:
            from robots.arx.pi05.execution import timing_steps
            commands, physics = timing_steps(policy_hz, command_hz, self.config['physics_dt'])
            self.config.update(commands_per_action=commands, physics_steps_per_command=physics,
                               rendering_dt=1.0 / command_hz)
        self.task = load_task_manifest(task_manifest)
        if self.task.success["evaluator"] == "water_pour_progress_v1":
            params = self.task.success["parameters"]
            objects = self.config.get("task_object_prims", {})
            particle_paths = {entry["particles_prim"]
                              for entry in self.config.get("particle_fluids", [])}
            if (params.get("kettle_prim") != objects.get("kettle")
                    or params.get("cup_prim") != objects.get("cup_red")
                    or params.get("particles_prim") not in particle_paths):
                raise ValueError("water progress evaluator bindings do not match the Isaac scene manifest")
        elif self.task.success["evaluator"] in {"pen_rack_progress_v1", "pen_tall_cup_progress_v2"}:
            params = self.task.success["parameters"]
            objects = self.config.get("task_object_prims", {})
            if (params.get("pen_prim") != objects.get("pen")
                    or params.get("rack_prim") != objects.get("pen_rack")):
                raise ValueError("pen rack progress evaluator bindings do not match the Isaac scene manifest")
        self.mapping_path = Path(mapping_path)
        self.mapping = MujocoMapping.from_json(self.mapping_path)
        self.camera_names = dict(camera_names or {name: name for name in ARX_CAMERA_NAMES})
        import os
        self._cameras_disabled = os.environ.get("ARX_ISAAC_NO_CAMERAS", "0") == "1"
        self._physics_only = os.environ.get("ARX_ISAAC_PHYSICS_ONLY", "0") == "1"
        self._side_video_config = json.loads(os.environ.get("ARX_ISAAC_SIDE_VIDEO", "null"))
        self._side_video = None
        self._selected_gpu = selected_gpu
        if self._side_video_config and self._cameras_disabled:
            raise ValueError('live side-front recording requires Isaac cameras to be enabled')
        if tuple(self.camera_names) != ARX_CAMERA_NAMES:
            raise ValueError(f"camera semantic order must be {ARX_CAMERA_NAMES}")
        app_config = {"headless": True, "renderer": "RaytracedLighting"}
        background = self.config.get("render_background")
        if isinstance(background, dict) and background.get("type") == "color":
            color = background.get("color", [0.68, 0.68, 0.68])
            if isinstance(color, (list, tuple)) and len(color) == 3:
                app_config["/rtx/background/source/type"] = "color"
                app_config["/rtx/background/source/color"] = tuple(float(x) for x in (*color, 1.0))
        from robots.arx.isaacsim_gpu import configure_isaac_app_gpu
        configure_isaac_app_gpu(app_config, self._selected_gpu,
                                default_gpu=0 if self._particle_resets else None)
        self._app = SimulationApp(app_config)
        import carb
        settings = carb.settings.get_settings()
        if self._particle_resets:
            for name in ("updateToUsd", "updateParticlesToUsd", "updateVelocitiesToUsd"):
                settings.set(f"/physics/{name}", True)
        settings.set("/rtx/post/aa/op", 0)
        settings.set("/rtx/post/histogram/enabled", False)
        if isinstance(background, dict) and background.get("type") == "color":
            color = background.get("color", [0.68, 0.68, 0.68])
            if (isinstance(color, (list, tuple)) and len(color) == 3
                    and all(np.isfinite(float(x)) for x in color)):
                settings.set("/rtx/background/source/type", "color")
                # RTX expects a four-component color setting (RGBA).
                settings.set("/rtx/background/source/color", tuple(float(x) for x in (*color, 1.0)))
        motion_blur_seconds = float(os.environ.get("ARX_ISAAC_MOTION_BLUR_SECONDS", "0"))
        if not np.isfinite(motion_blur_seconds) or motion_blur_seconds < 0:
            raise ValueError("ARX_ISAAC_MOTION_BLUR_SECONDS must be finite and non-negative")
        self._motion_blur_seconds = motion_blur_seconds
        self._last_camera_time = None
        # Replicator owns the enable switch during orchestrator captures.
        settings.set("/omni/replicator/captureMotionBlur", motion_blur_seconds > 0)
        settings.set("/rtx/post/motionblur/enabled", motion_blur_seconds > 0)
        if motion_blur_seconds > 0:
            settings.set("/omni/replicator/RTSubframes", 1)
            settings.set("/rtx/post/motionblur/maxBlurDiameterFraction", 0.5)
            settings.set("/rtx/post/motionblur/numSamples", 32)
        print(f"[ARX camera] motion_blur_seconds={motion_blur_seconds}; "
              "RTX motion-vector exposure capped at 5 frame durations", flush=True)
        self.data = SimpleNamespace(time=0.0)
        self._build_stage()
        self._wipe_ink = None
        ink_file = self.config.get("wipe_contact_ink")
        if ink_file:
            from robots.arx.wipe_contact_ink import WipeContactInk
            ink_path = (self.root / ink_file).resolve(strict=True)
            if not ink_path.is_relative_to(self.root):
                raise ValueError("Whiteboard ink input must be inside the scene bundle")
            self._wipe_ink = WipeContactInk(ink_path, self._stage, self._world, self.config["target_prim"])
        from robots.arx.manipulation_progress import WIPE
        if self.task.success["evaluator"] == WIPE:
            from robots.arx.isaac_manipulation_progress import IsaacManipulationProgress
            self._manipulation_progress = IsaacManipulationProgress(self)
        self._processor: ActionProcessor | None = None
        self._state_value = np.asarray(self.task.start_state, dtype=np.float32)
        self._steps = 0
        self._finished = False
        self._initial_target_z = 0.0
        self._hold = 0
        self._water_progress = None
        self._pen_rack_progress = None
        if self.task.success["evaluator"] == "water_pour_progress_v1":
            from robots.arx.evaluators import WaterPourProgressEvaluator
            self._water_progress = WaterPourProgressEvaluator(self.task.success["parameters"])
        elif self.task.success["evaluator"] == "pen_rack_progress_v1":
            from robots.arx.evaluators import PenRackProgressEvaluator
            self._pen_rack_progress = PenRackProgressEvaluator(
                self.task.success["parameters"], float(self.config["physics_dt"]))
        self._pen_tall_cup_progress = None
        if self.task.success["evaluator"] == "pen_tall_cup_progress_v2":
            from robots.arx.pen_tall_cup_progress import PenTallCupProgress
            self._pen_tall_cup_progress = PenTallCupProgress(self.task.success["parameters"])

    def _build_stage(self) -> None:
        """Bind a native USD stage to the supported Isaac Sim 5.1 runtime."""
        try:
            from omni.usd import get_context  # type: ignore
            from isaacsim.core.api import World  # type: ignore
            from isaacsim.core.prims import SingleArticulation as Articulation  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Isaac Sim core extensions are unavailable") from exc
        stage_path = self.config.get("stage") or self.config.get("usd")
        if not stage_path:
            raise ValueError("isaacsim.json requires 'stage'")
        if not get_context().open_stage(str((self.root / stage_path).resolve())):
            raise RuntimeError(f"could not open Isaac stage: {stage_path}")
        self._stage = get_context().get_stage()
        if self._particle_resets or self.config.get("wipe_contact_ink"):
            # Keep runtime particle and ink edits out of the source USD layers.
            self._stage.SetEditTarget(self._stage.GetSessionLayer())
        if self._particle_resets:
            from robots.arx.particle_fluids import restore_particles
            restore_particles(self._stage, self._particle_resets)
        if self._camera_calibration is not None:
            self._apply_camera_calibration()
        if self.config.get("urdf"):
            urdf_path = (self.root / self.config["urdf"]).resolve()
            if not urdf_path.is_file(): raise ValueError(f"configured ARX URDF is missing: {urdf_path}")
            if not self._stage.GetPrimAtPath(self.config["articulation_prim"]).IsValid():
                import omni.kit.commands  # type: ignore
                status, import_config = omni.kit.commands.execute("URDFCreateImportConfig")
                import_config.merge_fixed_joints = False
                import_config.convex_decomp = False
                import_config.import_inertia_tensor = True
                import_config.fix_base = False
                import_config.collision_from_visuals = False
                omni.kit.commands.execute("URDFParseAndImportFile", urdf_path=str(urdf_path), import_config=import_config)
                self._stage = get_context().get_stage()
            if not self._stage.GetPrimAtPath(self.config["articulation_prim"]).IsValid():
                raise RuntimeError("URDF import did not create the configured ARX articulation")
        self._world = World(physics_dt=float(self.config.get("physics_dt", 0.002)),
                            rendering_dt=float(self.config.get("rendering_dt", 1 / 60)))
        if self._particle_resets:
            context = self._world.get_physics_context()
            context.enable_gpu_dynamics(True)
            context.set_broadphase_type("GPU")
        self._articulation = Articulation(prim_path=self.config["articulation_prim"],
                                          name="arx_articulation")
        self._world.scene.add(self._articulation)
        self._task_articulations = []
        for index, spec in enumerate(self.config.get("task_articulations", [])):
            articulation = Articulation(prim_path=spec["prim_path"],
                                        name=f"task_articulation_{index}")
            self._world.scene.add(articulation)
            self._task_articulations.append((articulation, spec))
        self._cameras = {}
        self._camera_warp_maps = {}
        from isaacsim.core.prims import RigidPrim as RigidPrimView
        self._objects = None
        if self.config["object_prims"]:
            self._objects = RigidPrimView(prim_paths_expr=self.config["object_prims"], name="episode_objects")
            self._world.scene.add(self._objects)
        from isaacsim.core.prims import RigidPrim
        self._finger_view = RigidPrim(
            prim_paths_expr=self.config["finger_prims"], name="finger_contacts",
            contact_filter_prim_paths_expr=[[self.config["target_prim"]] for _ in self.config["finger_prims"]],
            track_contact_forces=True, max_contact_count=4096,
        )
        self._world.scene.add(self._finger_view)
        self._pen_rack_view = None
        if self.task.success["evaluator"] == "pen_rack_progress_v1":
            self._pen_rack_view = RigidPrim(
                prim_paths_expr=[self.task.success["parameters"]["pen_prim"]],
                name="pen_rack_contacts",
                contact_filter_prim_paths_expr=[
                    [self.task.success["parameters"]["rack_prim"]]],
                track_contact_forces=True, max_contact_count=4096,
            )
            self._world.scene.add(self._pen_rack_view)
        from robots.arx.manipulation_progress import EVALUATORS, WIPE
        self._manipulation_progress = None
        if self.task.success["evaluator"] in EVALUATORS - {WIPE}:
            from robots.arx.isaac_manipulation_progress import IsaacManipulationProgress
            self._manipulation_progress = IsaacManipulationProgress(self)
        self._world.reset()
        if not self._articulation.handles_initialized:
            raise RuntimeError("Isaac ARX articulation failed to initialize")
        self._joint_names = self.mapping.joint_names
        available = tuple(self._articulation.dof_names)
        hold = self.config.get("auxiliary_joint_hold", {}).get("joint_lift")
        self._auxiliary_hold = None
        if hold:
            if "joint_lift" not in available:
                raise ValueError("room auxiliary hold requires robot DOF joint_lift")
            if abs(float(self.config["initial_joint_positions"].get("joint_lift", float("nan")))
                   - float(hold["position_m"])) > 1e-5:
                raise ValueError("joint_lift hold target disagrees with the native reset")
            self._auxiliary_hold = (available.index("joint_lift"), float(hold["effort_N"]))
        missing = [name for names in self._joint_names for name in names if name not in available]
        if missing:
            raise ValueError(f"Isaac articulation is missing joints: {missing}")
        self._joint_indices = [[available.index(name) for name in names] for names in self._joint_names]
        # Runtime-only drive tuning, reapplied when fluid reset reopens the stage.
        import os
        from robots.arx.arm_control import resolve_arm_control
        arm_control = resolve_arm_control(self.config)
        kp_scale = arm_control["stiffness_scale"]
        kd_scale = arm_control["damping_scale"]
        effort_scale = arm_control["effort_scale"]
        if not np.isfinite([kp_scale, kd_scale, effort_scale]).all() or min(kp_scale, kd_scale, effort_scale) <= 0:
            raise ValueError("arm gain scales must be finite and positive")
        if kp_scale != 1 or kd_scale != 1:
            controller = self._articulation.get_articulation_controller()
            kp, kd = [np.asarray(values).copy() for values in controller.get_gains()]
            for channel in (*range(6), *range(7, 13)):
                kp[self._joint_indices[channel]] *= kp_scale
                kd[self._joint_indices[channel]] *= kd_scale
            controller.set_gains(kps=kp, kds=kd)
            print("ARX arm runtime gains:", {"stiffness_scale": kp_scale,
                  "damping_scale": kd_scale, "kp": kp.tolist(), "kd": kd.tolist()}, flush=True)
        if effort_scale != 1:
            controller = self._articulation.get_articulation_controller()
            efforts = np.asarray(controller.get_max_efforts()).copy()
            for channel in (*range(6), *range(7, 13)):
                efforts[self._joint_indices[channel]] *= effort_scale
            controller.set_max_efforts(efforts)
            print("ARX arm runtime effort limits:", efforts.tolist(), flush=True)
        self._initial_native = np.zeros(len(available), dtype=np.float32)
        for name, value in self.config["initial_joint_positions"].items():
            self._initial_native[available.index(name)] = value
        # Finger state is scene-specific.  In particular, a task may begin
        # with one gripper closed; preserve the measured prepared reset rather
        # than imposing the pen-scene open-jaw assumption here.
        # Never capture reset data after World.reset(): it initializes physics
        # by stepping, so the poses are already displaced by gravity/contact.
        initial = self.config["initial_object_poses"]
        self._object_poses = (
            np.asarray([initial[path]["position"] for path in self._objects.prim_paths], dtype=np.float32) if self._objects else np.empty((0, 3)),
            np.asarray([initial[path]["quaternion_wxyz"] for path in self._objects.prim_paths], dtype=np.float32) if self._objects else np.empty((0, 4)),
        )

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        if options:
            raise ValueError(f"unknown ARX reset options: {sorted(options)}")
        self._reset_native(seed)
        if self._wipe_ink is not None:
            sample = self.root.parent / "reset_geometry.json"
            if sample.is_file():
                self._check_wipe_reset(json.loads(sample.read_text()))
                self._reset_native(seed)
            self._wipe_ink.reset()
        if self._water_progress is not None and self._water_progress.max_spilled_fraction is not None:
            params = self.task.success["parameters"]
            from pxr import UsdGeom
            table = self._stage.GetPrimAtPath(params["spill_support_prim"])
            if not table.IsValid():
                raise ValueError("missing pour spill support")
            cache = UsdGeom.BBoxCache(0., [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy,
                                          UsdGeom.Tokens.render])
            self._spill_table_z = float(cache.ComputeWorldBound(table).ComputeAlignedRange().GetMax()[2])
            kettle = self._stage.GetPrimAtPath(params["kettle_prim"])
            volume = cache.ComputeUntransformedBound(kettle).ComputeAlignedRange()
            self._spill_kettle_bounds = np.asarray(volume.GetMin()), np.asarray(volume.GetMax())
        self._state_value = np.asarray(self.task.start_state, dtype=np.float32)
        self._processor = ActionProcessor(self.task, self._state_value)
        self._last_command = self._state_value.copy()
        self._steps = 0
        self._finished = False
        self._initial_target_z = self._target_position()[2] if not self._physics_only else 0.0
        self._hold = 0
        if self._water_progress is not None:
            params = self.task.success["parameters"]
            self._water_progress.reset(
                self._prim_position(self._stage.GetPrimAtPath(params["kettle_prim"]), "kettle")[2],
                self._prim_position(self._stage.GetPrimAtPath(params["cup_prim"]), "cup")[2],
            )
        if self._pen_rack_progress is not None:
            self._pen_rack_progress.reset(self._pen_rack_pen_height())
        if self._pen_tall_cup_progress is not None:
            self._pen_tall_cup_progress.reset(self._initial_target_z)
        if self._manipulation_progress is not None:
            self._manipulation_progress.reset()
        evaluation = self._evaluate(update_hold=False) if not self._physics_only else None
        observation = self._observation()
        staging_path = self.root / "initialized_staging.json"
        if staging_path.is_file():
            from robots.arx.initialized_staging import stage_initialized
            observation, report = stage_initialized(self, observation, json.loads(staging_path.read_text()))
            # The configured reset state must be the exact state produced by
            # this initialized reset path, including PhysX's settled readback.
            self._state_value = observation["state"].copy()
            observation["state"] = self._state_value.copy()
            self.task = dataclasses.replace(self.task, start_state=tuple(self._state_value.tolist()))
            self._processor = ActionProcessor(self.task, self._state_value)
            self._last_command = self._state_value.copy()
            self._initial_target_z = self._target_position()[2] if not self._physics_only else 0.0
            if self._water_progress is not None:
                params = self.task.success["parameters"]
                self._water_progress.reset(
                    self._prim_position(self._stage.GetPrimAtPath(params["kettle_prim"]), "kettle")[2],
                    self._prim_position(self._stage.GetPrimAtPath(params["cup_prim"]), "cup")[2],
                )
            if self._pen_rack_progress is not None:
                self._pen_rack_progress.reset(self._pen_rack_pen_height())
            if self._pen_tall_cup_progress is not None:
                self._pen_tall_cup_progress.reset(self._initial_target_z)
            if self._manipulation_progress is not None:
                self._manipulation_progress.reset()
            self._sync_initialized_reset_state()
        else:
            import os
            if (os.environ.get("ARX_ENABLE_NATIVE_STAGING") == "1"
                    or os.environ.get("ARX_SYNC_SETTLED_RESET") == "1"):
                # Adopt settled readback as command/filter authority, retaining
                # the original native reset configuration for future resets.
                self._sync_initialized_reset_state(preserve_original_reset=True)
                observation["state"] = self._state_value.copy()
        return observation, {"task": self.task.name, "terminal_reason": evaluation.reason if evaluation else None}

    def _check_wipe_reset(self, sample) -> None:
        geometry = self._stage.GetPrimAtPath(self.config["target_prim"])
        board = np.asarray(sample["board_to_world"])
        hull = np.asarray(sample["eraser_hull_local_m"])

        def clearance(matrix):
            projected = (hull @ matrix[:3, :3] + matrix[3, :3] - board[:3, 3]) @ board[:3, 0]
            return float(projected.min())

        before = self._world_matrix(geometry, "reset eraser")
        for _ in range(round(.08 / float(self.config["physics_dt"]))):
            self._step_world(render=False)
        after = self._world_matrix(geometry, "settled reset eraser")
        drift = float(np.linalg.norm(after[3, :3] - before[3, :3]))
        gap = min(clearance(before), clearance(after))
        if drift > .018 or gap < .015:
            raise ValueError(f"sampled Wipe reset unstable: eraser drift={drift:.4f} m, "
                             f"board clearance={gap:.4f} m")

    def _reset_native(self, seed: int | None) -> None:
        self._last_camera_time = None
        if self._particle_resets:
            # Rewind alone retains GPU solver history and cannot recreate lost
            # particles. Destroy the physics scene and open a fresh USD session.
            from isaacsim.core.api import World
            from omni.usd import get_context
            self._world.stop()
            self._world.clear()
            World.clear_instance()
            get_context().close_stage()
            self._build_stage()
        self._world.reset()
        if self._objects is not None:
            self._objects.set_world_poses(*self._object_poses)
            self._objects.set_velocities(np.zeros((len(self.config["object_prims"]), 6), dtype=np.float32))
        self._task_reset_diagnostics = []
        for articulation, spec in self._task_articulations:
            names = tuple(articulation.dof_names)
            positions = spec["initial_joint_positions"]
            if set(names) != set(positions):
                raise ValueError(f"task articulation reset must specify all DOFs: {names}")
            expected = np.asarray([positions[name] for name in names], dtype=np.float32)
            articulation.set_world_pose(position=np.asarray(spec["position"]),
                                        orientation=np.asarray(spec["quaternion_wxyz"]))
            articulation.set_linear_velocity(np.zeros(3))
            articulation.set_angular_velocity(np.zeros(3))
            articulation.set_joint_positions(expected)
            articulation.set_joint_velocities(np.zeros_like(expected))
            actual = np.asarray(articulation.get_joint_positions())
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6,
                                       err_msg="task articulation reset mismatch")
            self._task_reset_diagnostics.append(dict(prim_path=spec["prim_path"],
                joint_names=list(names), expected=expected.tolist(), actual=actual.tolist()))
        self._articulation.set_joint_positions(self._initial_native.copy())
        self._articulation.set_joint_velocities(np.zeros_like(self._initial_native))
        self._set_targets(self._initial_native.copy())
        if self._particle_resets:
            from robots.arx.particle_fluids import restore_particles
            restore_particles(self._stage, self._particle_resets)
        if self._task_articulations:
            # Match the native scene validator: PhysX must flush teleported
            # articulated links before the first camera observation. Reapply
            # both authoritative poses afterwards: the flush can perturb a
            # commanded robot or an unactuated task hinge by one substep.
            self._step_world(render=False)
            for articulation, spec in self._task_articulations:
                names = tuple(articulation.dof_names)
                expected = np.asarray([spec["initial_joint_positions"][name] for name in names], dtype=np.float32)
                articulation.set_world_pose(position=np.asarray(spec["position"]),
                                            orientation=np.asarray(spec["quaternion_wxyz"]))
                articulation.set_linear_velocity(np.zeros(3))
                articulation.set_angular_velocity(np.zeros(3))
                articulation.set_joint_positions(expected)
                articulation.set_joint_velocities(np.zeros_like(expected))
            self._articulation.set_joint_positions(self._initial_native.copy())
            self._articulation.set_joint_velocities(np.zeros_like(self._initial_native))
            self._set_targets(self._initial_native.copy())
        self._settle_task_objects()
        # Settling can move the robot under gravity as well as the task object.
        # Always restore its configured reset state (or initialized staged
        # state) and targets after settling, regardless of staging metadata.
        self._articulation.set_joint_positions(self._initial_native.copy())
        self._articulation.set_joint_velocities(np.zeros_like(self._initial_native))
        self._set_targets(self._initial_native.copy())
        self.data.time = 0.0
        if not (self.root / "initialized_staging.json").is_file():
            self._world.render()

    def _sync_initialized_reset_state(self, *, preserve_original_reset: bool = False) -> None:
        """Persist simulator readback as the reset authority for this candidate."""
        actual = np.asarray(self._articulation.get_joint_positions(), dtype=np.float32)
        if not preserve_original_reset:
            self._initial_native = actual.copy()
        for channel, names in enumerate(self._joint_names):
            if not names:
                continue
            indices = [tuple(self._articulation.dof_names).index(name) for name in names]
            value = float(np.mean(np.abs(actual[indices])) if channel in (6, 13)
                          else np.mean(actual[indices]))
            if channel in (6, 13):
                value = self.mapping.finger_to_hardware_gripper(channel, value, tolerance=0.1)
            self.task = dataclasses.replace(
                self.task,
                start_state=tuple(value if i == channel else old
                                  for i, old in enumerate(self.task.start_state)))
        self._state_value = np.asarray(self.task.start_state, dtype=np.float32)
        self._processor = ActionProcessor(self.task, self._state_value)
        self._last_command = self._state_value.copy()

    def _settle_task_objects(self) -> None:
        """Let task articulations settle before publishing the reset state."""
        if not self._task_articulations:
            return
        seconds = float(self.config.get("reset_settle_seconds", 0.25))
        staging_path = self.root / "initialized_staging.json"
        if staging_path.is_file():
            with staging_path.open() as stream:
                seconds = float(json.load(stream).get("settle_seconds", seconds))
        steps = max(1, int(np.ceil(seconds / float(self.config["physics_dt"]))))
        for _ in range(steps):
            self._step_world(render=False)
        if self._objects is not None:
            positions, orientations = self._objects.get_world_poses()
            self._object_poses = (np.asarray(positions).copy(), np.asarray(orientations).copy())
        # Episode time is reset after settling; the policy sees the stable pose
        # as frame zero, while physical time spent in reset is not episode time.

    def _observation(self) -> dict[str, np.ndarray]:
        cameras = self._capture_cameras()
        self._state_value = self._state()
        return {"state": self._state_value.copy(), **cameras}

    def _state(self) -> np.ndarray:
        native = np.asarray(self._articulation.get_joint_positions(), dtype=np.float32)
        values = np.asarray(self.task.start_state, dtype=np.float32).copy()
        for channel, indices in enumerate(self._joint_indices):
            if not indices:
                continue
            value = (float(np.mean(np.abs(native[indices]))) if channel in (6, 13)
                     else float(np.mean(native[indices])))
            if channel in (6, 13):
                value = self.mapping.finger_to_hardware_gripper(channel, value, tolerance=0.1)
            values[channel] = value
        return values

    def _capture_cameras(self) -> dict[str, np.ndarray]:
        if self._wipe_ink is not None:
            self._wipe_ink.flush()
        if self._cameras_disabled:
            return {name: np.zeros((240, 320, 3), dtype=np.uint8) for name in ARX_CAMERA_NAMES}
        import omni.replicator.core as rep
        capture_started = time.perf_counter()
        warmup = not self._cameras
        if not self._cameras:
            self._render_products = []
            for semantic, prim in self.config["camera_prims"].items():
                resolution = tuple(self._camera_render_geometry[semantic]["resolution"]) if self._camera_calibration is not None else (320, 240)
                product = rep.create.render_product(prim, resolution)
                annotator = rep.AnnotatorRegistry.get_annotator("rgb")
                annotator.attach([product])
                self._render_products.append(product)
                self._cameras[semantic] = annotator
            if self._side_video_config:
                from robots.arx.isaac_side_video import SideVideo
                try:
                    self._side_video = SideVideo(self, self._side_video_config)
                except Exception as exc:
                    from zetta.evolution.jsonio import atomic_write_json
                    atomic_write_json(Path(self._side_video_config['output']).with_suffix('.json'),
                                      {'status': 'failed', 'source': 'live_rollout', 'error': str(exc)})
        render_started = time.perf_counter()
        if getattr(self, "_motion_blur_seconds", 0) > 0:
            import carb
            previous = self._last_camera_time
            elapsed = self.data.time - previous if previous is not None else 0.0
            # Real-time RTX blur extrapolates motion vectors, rather than
            # integrating physics over an exposure. Repeated stationary renders
            # erase that history, so capture exactly once after physics moves.
            fraction = min(5.0, self._motion_blur_seconds / elapsed) if elapsed > 0 else 0.0
            carb.settings.get_settings().set("/rtx/post/motionblur/exposureFraction", fraction)
            if previous is None:
                # New render products need pipeline/annotator warm-up. Reset
                # has no motion history to preserve, so use the proven static
                # capture sequence before switching to single-frame captures.
                for _ in range(3):
                    rep.orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=False)
            else:
                rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=False)
        else:
            for _ in range(3):
                rep.orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=False)
        render_seconds = time.perf_counter() - render_started
        result = {}
        for name, annotator in self._cameras.items():
            frame = np.asarray(annotator.get_data())
            if frame.ndim == 3 and frame.shape[-1] >= 3:
                frame = frame[..., :3]
            expected_shape = tuple(reversed(self._camera_render_geometry[name]["resolution"])) + (3,) if self._camera_calibration is not None else (240, 320, 3)
            if frame.shape != expected_shape:
                raise RuntimeError(f"Isaac camera {name} returned unexpected shape {frame.shape}")
            if self._camera_calibration is not None:
                frame = self._apply_camera_warp(name, frame)
            result[name] = np.array(frame, dtype=np.uint8, copy=True, order="C")
        # Only commit history after all camera buffers passed validation.
        if getattr(self, "_motion_blur_seconds", 0) > 0:
            self._last_camera_time = self.data.time
        if self._side_video is not None:
            self._side_video.write()
        import os
        timing_path = os.environ.get("ARX_RENDER_TIMING_PATH")
        if timing_path:
            path = Path(timing_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            record = {
                "capture_index": getattr(self, "_render_capture_index", 0),
                "simulation_time_s": float(self.data.time),
                "warmup": warmup,
                "camera_names": list(result),
                "render_seconds": render_seconds,
                "capture_seconds": time.perf_counter() - capture_started,
            }
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record) + "\n")
            self._render_capture_index = record["capture_index"] + 1
        return result

    def _apply_camera_warp(self, semantic: str, frame: np.ndarray) -> np.ndarray:
        """Map reference pinhole RGB through per-device inverse(A)/inverse-Brown geometry."""
        view = {"front_rgb": "front", "left_rgb": "left", "right_rgb": "right"}[semantic]
        if view not in self._camera_warp_maps:
            cv2 = __import__("cv2")
            calib = self._camera_calibration
            camera = calib["cameras"][view]
            reference = camera_reference_intrinsics(calib, view)
            self._camera_warp_maps[view] = camera_warp_maps(
                camera, reference, render_K=self._camera_render_geometry[semantic]["K"])
        cv2 = __import__("cv2")
        return cv2.remap(frame, *self._camera_warp_maps[view], interpolation=cv2.INTER_LINEAR)

    def _apply_camera_calibration(self) -> None:
        """Author calibrated camera mounts and reference pinhole intrinsics in the USD stage."""
        from pxr import Gf, UsdGeom  # type: ignore
        calibration = self._camera_calibration
        self._camera_render_geometry = {}
        optical_to_usd = np.diag([1.0, -1.0, -1.0, 1.0])
        for semantic, view in (("front_rgb", "front"), ("left_rgb", "left"), ("right_rgb", "right")):
            path = self.config["camera_prims"][semantic]
            camera_prim = self._stage.GetPrimAtPath(path)
            if not camera_prim or not camera_prim.IsValid():
                raise ValueError(f"calibrated camera prim is missing: {path}")
            camera = calibration["cameras"][view]
            reference = camera_reference_intrinsics(calibration, view)
            geometry = camera_render_geometry(camera, reference)
            declared = self.config.get("camera_render_geometry", {}).get(semantic)
            if declared is not None and declared != geometry:
                raise ValueError(f"converted camera render geometry disagrees with calibration: {semantic}")
            self._camera_render_geometry[semantic] = geometry
            width, height = geometry["resolution"]
            K = np.asarray(geometry["K"])
            expected_parent = camera["parent_link_normalized"]
            actual_parent = str(camera_prim.GetParent().GetPath()).rsplit("/", 1)[-1]
            normalized_parent = {"left_arm_link6": "left_link6",
                                 "right_arm_link6": "right_link16"}.get(actual_parent, actual_parent)
            if normalized_parent != expected_parent:
                raise ValueError(f"camera {path} parent {actual_parent!r} does not match calibration {expected_parent!r}")
            optical = np.asarray(camera["T_parent_from_optical_camera"], dtype=np.float64)
            if optical.shape != (4, 4):
                raise ValueError(f"invalid camera extrinsic matrix for {view}")
            local_usd = optical @ optical_to_usd
            xform = UsdGeom.Xformable(camera_prim)
            xform.MakeMatrixXform().Set(Gf.Matrix4d(local_usd.T.tolist()))
            usd_camera = UsdGeom.Camera(camera_prim)
            if not usd_camera:
                raise ValueError(f"camera binding is not a USD camera: {path}")
            focal = 10.0
            usd_camera.CreateFocalLengthAttr().Set(focal)
            usd_camera.CreateHorizontalApertureAttr().Set(focal * width / K[0, 0])
            usd_camera.CreateVerticalApertureAttr().Set(focal * height / K[1, 1])
            usd_camera.CreateHorizontalApertureOffsetAttr().Set(0.0)
            usd_camera.CreateVerticalApertureOffsetAttr().Set(0.0)

    def step(self, action: np.ndarray):
        if self._processor is None or self._finished:
            raise RuntimeError("reset is required before step, and stepping after terminal is invalid")
        target, diagnostic = self._processor.process(action)
        commands = interpolate_commands(self._last_command, target, self.config.get("commands_per_action", 4))
        import os
        from robots.arx.arm_control import resolve_arm_control
        if resolve_arm_control(self.config)["direct_targets"]:
            # Hold the new target from the first physics substep. Keep gripper
            # processing and ordinary force-drive dynamics, never teleport joints.
            commands = [target.copy() for _ in commands]
        for command in commands:
            self._apply_command(command)
        self._last_command = target.copy()
        self._state_value = self._state()
        self._steps += 1
        evaluation = (
            self._evaluate(update_hold=self._pen_rack_progress is None)
            if not self._physics_only else None
        )
        terminated = bool(evaluation and (evaluation.success or evaluation.failure))
        truncated = self._steps >= self.task.max_steps and not terminated
        self._finished = terminated or truncated
        info = {"task": self.task.name, "processed_action": target.copy(), "terminated": False, "truncated": truncated,
                "terminal_reason": evaluation.reason if evaluation else ("time_limit" if truncated else None),
                "progress": evaluation.progress if evaluation else 0.0, "evaluation": dataclasses.asdict(evaluation) if evaluation else {},
                "filter": dataclasses.asdict(diagnostic)}
        info["terminated"] = terminated
        return self._observation(), float(evaluation.success if evaluation else 0.0), terminated, truncated, info

    def _target_position(self) -> np.ndarray:
        prim = self._stage.GetPrimAtPath(self.config["target_prim"])
        return self._prim_position(prim, "target")

    def _prim_position(self, prim: Any, label: str) -> np.ndarray:
        if not prim or not prim.IsValid():
            raise RuntimeError(f"configured Isaac {label} prim is missing")
        from pxr import UsdGeom  # type: ignore
        matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0)
        return np.asarray(matrix.ExtractTranslation(), dtype=np.float64)

    def _world_matrix(self, prim: Any, label: str) -> np.ndarray:
        if not prim or not prim.IsValid():
            raise RuntimeError(f"configured Isaac {label} prim is missing")
        from pxr import UsdGeom  # type: ignore
        return np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0),
                          dtype=np.float64)

    def _fluid_points_in_cup_frame(self, particles_path: str, cup_world: np.ndarray) -> np.ndarray:
        from pxr import UsdGeom  # type: ignore
        prim = self._stage.GetPrimAtPath(particles_path)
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

    def _gripper_position(self) -> np.ndarray:
        positions = [self._prim_position(self._stage.GetPrimAtPath(path), "finger") for path in self.config["finger_prims"]]
        return np.mean(positions, axis=0)

    def _contacts(self) -> tuple[bool, bool]:
        forces = np.asarray(self._finger_view.get_contact_force_matrix(dt=float(self.config["physics_dt"])))
        touched = np.linalg.norm(forces, axis=-1).reshape(2, -1).max(axis=1) > 1e-5
        return bool(touched[0]), bool(touched[1])

    def _pen_rack_pen_height(self) -> float:
        positions, _ = self._pen_rack_view.get_world_poses(clone=False)
        return float(positions[0, 2])

    def _evaluate_pen_rack(self, *, update_hold: bool):
        # PhysX returns point counts per filtered shape pair. A force-matrix
        # entry aggregates all points in that pair into a single vector.
        _, _, _, _, counts, _ = self._pen_rack_view.get_contact_force_data(clone=False)
        velocities = np.asarray(self._pen_rack_view.get_velocities(clone=False))[0]
        return self._pen_rack_progress.evaluate(
            pen_z=self._pen_rack_pen_height(),
            rack_contact_points=int(np.sum(counts)),
            linear_speed=float(np.linalg.norm(velocities[:3])),
            angular_speed=float(np.linalg.norm(velocities[3:])),
            update_hold=update_hold,
        )

    def _evaluate(self, *, update_hold: bool = True):
        from robots.arx.evaluators import Evaluation
        evaluator = self.task.success["evaluator"]
        if self._manipulation_progress is not None:
            return self._manipulation_progress.evaluate(update_hold)
        if evaluator == "unscored":
            return Evaluation(False, False, None, 0.0, self._hold, 0.0, 0.0, (False, False))
        if evaluator == "articulation_joint_and_support_v1":
            p = self.task.success["parameters"]
            if not self._task_articulations:
                raise RuntimeError("success evaluator requires a task articulation")
            art = next((a for a, s in self._task_articulations if s["prim_path"] == p["articulation_prim"]), None)
            if art is None:
                raise RuntimeError(f"success articulation is not configured: {p['articulation_prim']}")
            names = tuple(art.dof_names)
            q = np.asarray(art.get_joint_positions(), dtype=float)
            angle = float(q[names.index(p["joint_name"])])
            target = self._prim_position(self._stage.GetPrimAtPath(p["target_prim"]), "success target")
            support = self._prim_position(self._stage.GetPrimAtPath(p["support_prim"]), "support")
            on_table = (target[2] >= support[2] + float(p["support_min_offset_m"]) and
                        target[2] <= support[2] + float(p["support_max_offset_m"]) and
                        np.linalg.norm(target[:2] - support[:2]) <= float(p["support_xy_tolerance_m"]))
            success = abs(angle) < float(p["max_abs_joint_rad"]) and on_table
            return Evaluation(bool(success), False, "success" if success else None, 1.0 if success else 0.0,
                              1 if success else 0, float(target[2]), 0.0, (False, False))
        if evaluator == "water_pour_progress_v1":
            params = self.task.success["parameters"]
            kettle = self._prim_position(self._stage.GetPrimAtPath(params["kettle_prim"]), "kettle")
            cup_matrix = self._world_matrix(self._stage.GetPrimAtPath(params["cup_prim"]), "cup")
            cup_up = cup_matrix[2, :3]
            cup_up /= max(float(np.linalg.norm(cup_up)), 1e-12)
            upright_limit = np.cos(np.deg2rad(float(params["cup_upright_tolerance_deg"])))
            cup_upright = bool(float(cup_up[2]) >= upright_limit)
            points_local = self._fluid_points_in_cup_frame(params["particles_prim"], cup_matrix)
            fraction = self._water_progress.fluid_fraction_in_cup(points_local)
            spilled = None
            if self._water_progress.max_spilled_fraction is not None:
                table_z = self._spill_table_z
                world_z = points_local @ cup_matrix[:3, 2] + cup_matrix[3, 2]
                kettle_world = self._world_matrix(self._stage.GetPrimAtPath(params["kettle_prim"]), "kettle")
                cup_to_kettle = cup_matrix @ np.linalg.inv(kettle_world)
                kettle_points = points_local @ cup_to_kettle[:3, :3] + cup_to_kettle[3, :3]
                low, high = self._spill_kettle_bounds
                inside_kettle = np.all((kettle_points >= low) & (kettle_points <= high), axis=1)
                spilled = self._water_progress.spilled_fraction(
                    points_local, world_z, table_z, self.data.time,
                    params["spill_height_tolerance_m"], params["spill_dwell_seconds"],
                    inside_kettle=inside_kettle)
            return self._water_progress.evaluate(
                kettle_z=float(kettle[2]), cup_z=float(cup_matrix[3, 2]),
                fluid_fraction=fraction, cup_upright=cup_upright, spilled_fraction=spilled,
            )
        if evaluator == "pen_tall_cup_progress_v2":
            from scripts.characterization.stage_records import offset, relative
            state = self._pen_tall_cup_progress
            params = self.task.success["parameters"]
            pen = self._world_matrix(self._stage.GetPrimAtPath(params["pen_prim"]), "pen").T
            rack = self._world_matrix(self._stage.GetPrimAtPath(params["rack_prim"]), "rack").T
            cup = rack @ offset(state.spec.cup_origin_m)
            fingers = [self._prim_position(self._stage.GetPrimAtPath(path), "finger")
                       for path in self.config["finger_prims"]]
            return state.evaluate(pen, relative(cup, pen), fingers, self._contacts(),
                                  self.data.time, update=update_hold)
        if evaluator == "pen_rack_progress_v1":
            return self._evaluate_pen_rack(update_hold=update_hold)
        target = self._target_position()
        gripper = self._gripper_position()
        params = self.task.success["parameters"]
        failure_params = self.task.failure["parameters"]
        lift = float(target[2] - self._initial_target_z)
        contacts = self._contacts()
        candidate = lift >= float(params["lift_height_m"]) and (not params["require_bilateral_finger_contact"] or all(contacts))
        if update_hold:
            self._hold = self._hold + 1 if candidate else 0
        failure = bool(target[2] < float(failure_params["unrecoverable_drop_z"]) or np.any(target < np.asarray(failure_params["workspace_min"])) or np.any(target > np.asarray(failure_params["workspace_max"])))
        success = (self._hold >= int(params["hold_steps"]) and not failure
                   and self.task.success['evaluator'] != 'pen_scene_unscored_v1')
        reason = "unsafe_target_pose" if failure else "success" if success else None
        return Evaluation(success, failure, reason, min(max(lift / float(params["lift_height_m"]), 0.0), 1.0), self._hold, float(target[2]), lift, contacts)

    def _set_targets(self, native: np.ndarray) -> None:
        from isaacsim.core.utils.types import ArticulationAction
        self._articulation.apply_action(ArticulationAction(joint_positions=native))

    def _step_world(self, *, render: bool = False) -> None:
        auxiliary_hold = getattr(self, "_auxiliary_hold", None)
        if auxiliary_hold is not None:
            joint_index, effort = auxiliary_hold
            self._articulation.set_joint_efforts(
                np.asarray([effort], dtype=np.float32),
                joint_indices=np.asarray([joint_index], dtype=np.int32))
        self._world.step(render=render)

    def _apply_command(self, command: np.ndarray) -> None:
        # Policy channels only replace their mapped DOFs. Hold all other DOFs
        # at reset targets; using readback here ratchets gravity-induced head
        # sag into the next target and progressively tilts the front camera.
        native = self._initial_native.copy()
        for channel, indices in enumerate(self._joint_indices):
            if not indices:
                continue
            value = float(command[channel])
            if channel in (6, 13):
                value = self.mapping.hardware_gripper_to_finger(channel, value, tolerance=0.1)
                signs = self.config.get('finger_joint_signs')
                if signs is not None:
                    native[indices] = value * np.asarray(signs[0 if channel == 6 else 1])
                    continue
            native[indices] = value
        self._set_targets(native)
        import os
        tracking_path = os.environ.get("ARX_ARM_TRACKING_PATH")
        tracking = []
        for _ in range(int(self.config.get("physics_steps_per_command", 10))):
            self._step_world(render=False)
            self.data.time += float(self.config["physics_dt"])
            if self._pen_rack_progress is not None and not self._physics_only:
                self._evaluate_pen_rack(update_hold=True)
            if tracking_path:
                tracking.append({"step": self._steps + 1,
                    "simulation_time_s": float(self.data.time),
                    "command": np.asarray(command).tolist(),
                    "actual": self._state().tolist()})
        if tracking:
            with open(tracking_path, "a") as stream:
                stream.writelines(json.dumps(record) + "\n" for record in tracking)

    def privileged_observation(self):
        from pxr import UsdGeom, Gf
        prim = self._stage.GetPrimAtPath(self.config["target_prim"])
        transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0)
        target = np.asarray(transform.Transform(Gf.Vec3d(*self.config.get("target_local_center", [0., 0., 0.]))))
        evaluation = self._evaluate(update_hold=False)
        state = self._state_value
        gripper = self._gripper_position()
        distance = float(np.linalg.norm(target - gripper))
        delta = target - gripper
        logical_id = str(self.task.success["parameters"].get("target_logical_id", self.task.name))
        return PrivilegedObservation(
            schema_version="arx.privileged.observation.v1",
            selected={"manipulated_object": {"logical_id": logical_id, "position_m": target.tolist()}, "target": {"logical_id": logical_id, "position_m": target.tolist()}, "target_gripper_distance_m": distance, "target_gripper_delta_x_m": float(delta[0]), "target_gripper_delta_y_m": float(delta[1]), "target_gripper_delta_z_m": float(delta[2]), "gripper_midpoint_position_m": gripper.tolist(), "distance_reference": "finger_body_midpoint_to_target_geometry_center"},
            interaction={"gripper_closed": bool(state[13] >= -2.0), "gripper_closed_convention": "one_when_closed_v1", "gripper_contact": bool(any(evaluation.finger_contacts)), "grasped": bool(all(evaluation.finger_contacts)), "released_now": False, "released_ever": False, "lift_m": evaluation.lift, "stage": "complete" if evaluation.success else "transport" if all(evaluation.finger_contacts) else "pregrasp", "success": evaluation.success, "failure": evaluation.failure},
            contact_summary={"robot_count": int(sum(evaluation.finger_contacts)), "gripper_count": int(sum(evaluation.finger_contacts)), "force_available": False, "max_normal_force_n": 0.0}, joint_summary={"count": 14, "normalized": {f"joint_{i}": float(v) for i, v in enumerate(state)}}, simulation={"time_s": float(self.data.time)})

    def physics_diagnostics(self):
        """Capture geometric task and gripper poses for private offline analysis."""
        from pxr import UsdGeom, UsdPhysics

        required = ("task_object_prims", "target_prim", "finger_prims", "gripper_reference_prim")
        if any(not self.config.get(key) for key in required):
            raise ValueError("Isaac scene is missing declared task-object or gripper geometry bindings")

        def pose(path):
            prim=self._stage.GetPrimAtPath(path)
            if not prim.IsValid():
                raise ValueError(f"configured task object prim is missing: {path}")
            transform=UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0)
            position=transform.ExtractTranslation()
            quat=transform.ExtractRotationQuat()
            return {"position_m":[float(v) for v in position],
                    "quaternion_wxyz":[float(quat.GetReal()),*[float(v) for v in quat.GetImaginary()]]}

        positions, orientations = self._objects.get_world_poses() if self._objects else ([], [])
        def gripper_geometry(wrist_prim, finger_prims):
            fingers = {path: pose(path) for path in finger_prims}
            wrist = pose(wrist_prim)
            midpoint = np.mean([finger["position_m"] for finger in fingers.values()], axis=0)
            return {
                "finger_poses": fingers,
                "gripper_pose": {"position_m": midpoint.tolist(),
                                 "quaternion_wxyz": wrist["quaternion_wxyz"]},
                "wrist_pose": wrist,
                "gripper_reference_prim": wrist_prim,
            }

        gripper = gripper_geometry(self.config["gripper_reference_prim"], self.config["finger_prims"])
        left_geometry = {}
        if self._water_progress is not None:
            # Native portable PourWater bundles put both catches beside their wrist link.
            left_wrist = self.config["camera_prims"]["left_rgb"].rsplit("/", 1)[0]
            bodies = left_wrist.rsplit("/", 1)[0]
            left_fingers = [f"{bodies}/left_arm_{catch}_catch" for catch in ("left", "right")]
            left_geometry = {f"left_{key}": value for key, value in
                             gripper_geometry(left_wrist, left_fingers).items()}
        lift_joint=UsdPhysics.Joint.Get(self._stage, '/World/Joints/joint_lift')
        lift_pose=None
        if lift_joint and lift_joint.GetBody1Rel().GetTargets():
            from pxr import Gf
            body=str(lift_joint.GetBody1Rel().GetTargets()[0])
            local=lift_joint.GetLocalPos1Attr().Get()
            matrix=UsdGeom.Xformable(self._stage.GetPrimAtPath(body)).ComputeLocalToWorldTransform(0.0)
            anchor=matrix.Transform(Gf.Vec3d(*local))
            body_pose=pose(body)
            local_rotation=lift_joint.GetLocalRot1Attr().Get()
            body_q=Gf.Quatd(body_pose['quaternion_wxyz'][0],*body_pose['quaternion_wxyz'][1:])
            joint_q=body_q*local_rotation
            lift_pose={"position_m":[float(v) for v in anchor],
                       "quaternion_wxyz":[float(joint_q.GetReal()),*[float(v) for v in joint_q.GetImaginary()]]}
        object_poses={logical_id:pose(path) for logical_id,path in
                      self.config.get('task_object_prims',{}).items()}
        target_id=next((key for key,path in self.config.get('task_object_prims',{}).items()
                        if path==self.config['target_prim']),None)
        if target_id is None:
            raise ValueError("target_prim must have an explicit task object ID binding")
        wipe_geometry = {}
        if self._wipe_ink is not None:
            base = self._stage.GetPrimAtPath("/PlacedRobot/Bodies/right_base_link")
            world_time = float(self._world.current_time)
            last_contact = self._wipe_ink.last_panel_contact_time
            wipe_geometry["wipe"] = {
                "board_to_world": np.linalg.inv(self._wipe_ink.board_inverse).tolist(),
                "right_arm_base_to_world": self._world_matrix(base, "right arm base").T.tolist(),
                "last_panel_contact_time_s": last_contact,
                "last_panel_contact_yz_m": self._wipe_ink.last_panel_contact_yz,
                "panel_contact_recent": last_contact is not None and world_time - last_contact <= .055,
                "ink_remaining_fraction": self._wipe_ink.remaining_fraction(),
            }
            import os
            if os.environ.get("ARX_HEARTBEAT_EXPERIMENT_V3") == "1":
                wipe_geometry["wipe"]["remaining_ink_cells"] = self._wipe_ink.remaining_cells()
        return {"schema_version":"arx.rollout.geometry.v1",
            **wipe_geometry,
            "world_time_s": float(self._world.current_time),
                "task_objects":object_poses,"target_object_id":target_id,
                "target_object_pose":object_poses[target_id],
                **gripper, **left_geometry,
                "lift_joint_pose":lift_pose,
                "task_articulations": [{"prim_path": spec["prim_path"],
                    "root_pose": pose(spec["prim_path"]),
                    "joint_names": list(articulation.dof_names),
                    "joint_positions": np.asarray(articulation.get_joint_positions()).tolist()}
                    for articulation, spec in self._task_articulations],
                "objects": {path: {"position": p.tolist(), "quaternion_wxyz": q.tolist()}
                            for path, p, q in zip(self._objects.prim_paths if self._objects else [], positions, orientations)}}

    def close(self) -> None:
        # Episode closure must return so the gateway can commit its terminal result.
        # Kit shutdown is process-level teardown, owned by the worker instead.
        self._finished = True
        if self._wipe_ink is not None:
            self._wipe_ink.close()
        if self._side_video is not None:
            self._side_video.close()
            self._side_video = None
        if getattr(self, "_world", None) is not None:
            self._world.stop()

    def shutdown_runtime(self) -> None:
        if self._side_video is not None:
            self._side_video.close()
            self._side_video = None
        app = getattr(self, "_app", None)
        if app is not None:
            self._app = None
            app.close()

