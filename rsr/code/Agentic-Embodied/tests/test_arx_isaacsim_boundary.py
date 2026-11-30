from pathlib import Path

import numpy as np
import pytest

from robots.arx.gateway.backend import DirectBackend
from robots.arx.isaacsim_scene import load_isaac_scene


def test_policy_commands_preserve_unmapped_joint_reset_targets():
    from types import SimpleNamespace
    from robots.arx.isaacsim_environment import ArxIsaacSimEnv

    env = ArxIsaacSimEnv.__new__(ArxIsaacSimEnv)
    env._initial_native = np.array([0.1, 0.65, 0.0], dtype=np.float32)
    env._joint_indices = [[2]]
    env._articulation = SimpleNamespace(get_joint_positions=lambda: np.array([0.2, 0.9, 0.3]))
    env._world = SimpleNamespace(step=lambda **kwargs: None)
    env.config = {'physics_dt': .002, 'physics_steps_per_command': 1}
    env.data = SimpleNamespace(time=0.)
    targets = []
    env._set_targets = lambda value: targets.append(value.copy())
    for value in (0.4, 0.5):
        env._apply_command(np.array([value]))
    np.testing.assert_allclose(targets, [[0.1, 0.65, 0.4], [0.1, 0.65, 0.5]])
    np.testing.assert_allclose(env._initial_native, [0.1, 0.65, 0.0])


@pytest.mark.parametrize("first_capture", [False, True])
def test_motion_blur_capture_preserves_history_without_advancing_physics(monkeypatch, first_capture):
    import sys
    from types import SimpleNamespace
    from robots.arx.isaacsim_environment import ArxIsaacSimEnv

    calls, settings = [], {}
    rep = SimpleNamespace(orchestrator=SimpleNamespace(step=lambda **kw: calls.append(kw)))
    omni = __import__("types").ModuleType("omni")
    replicator = __import__("types").ModuleType("omni.replicator")
    omni.replicator = replicator
    replicator.core = rep
    monkeypatch.setitem(sys.modules, "omni", omni)
    monkeypatch.setitem(sys.modules, "omni.replicator", replicator)
    monkeypatch.setitem(sys.modules, "omni.replicator.core", rep)
    monkeypatch.setitem(sys.modules, "carb", SimpleNamespace(settings=SimpleNamespace(
        get_settings=lambda: SimpleNamespace(set=lambda k, v: settings.update({k: v})))))
    env = ArxIsaacSimEnv.__new__(ArxIsaacSimEnv)
    env._cameras_disabled = False
    # Model an annotator whose buffer is empty until the warm-up completes.
    env._cameras = {"front_rgb": SimpleNamespace(get_data=lambda:
        np.zeros((240, 320, 4)) if not first_capture or len(calls) >= 3 else np.array([]))}
    env._camera_calibration = None
    env._side_video = None
    env._motion_blur_seconds = 0.02
    env._last_camera_time = None if first_capture else 0.0
    env.data = SimpleNamespace(time=0.05)
    env._capture_cameras()
    expected = [dict(rt_subframes=4, delta_time=0.0, pause_timeline=False)] * 3 if first_capture else [dict(rt_subframes=1, delta_time=0.0, pause_timeline=False)]
    assert calls == expected
    assert settings["/rtx/post/motionblur/exposureFraction"] == pytest.approx(0 if first_capture else 0.4)
    assert env._last_camera_time == 0.05
    assert env.data.time == 0.05
    env._capture_cameras()
    assert settings["/rtx/post/motionblur/exposureFraction"] == 0


def test_unknown_backend_is_rejected_without_importing_simulator(tmp_path):
    with pytest.raises(ValueError, match="unsupported ARX simulator backend"):
        DirectBackend(scene=tmp_path, mapping=tmp_path / "mapping.json",
                      task=tmp_path / "task.yaml", seed=0, backend="nope")


def test_isaac_adapter_reports_action_contract_without_isaac_runtime(tmp_path):
    (tmp_path / "isaacsim.json").write_text('{"stage":"scene.usd"}')
    with pytest.raises((RuntimeError, ValueError), match="Isaac Sim backend requires|unsupported Isaac scene schema"):
        DirectBackend(scene=tmp_path, mapping=tmp_path / "mapping.json",
                      task=tmp_path / "task.yaml", seed=0, backend="isaacsim")


def test_isaac_adapter_requires_fluid_reset_payload(monkeypatch, tmp_path):
    import sys
    from types import ModuleType
    from robots.arx.isaacsim_environment import ArxIsaacSimEnv

    isaacsim = ModuleType("isaacsim")
    isaacsim.SimulationApp = object
    monkeypatch.setitem(sys.modules, "isaacsim", isaacsim)
    monkeypatch.setitem(sys.modules, "omni", ModuleType("omni"))
    (tmp_path / "scene.usd").write_text("#usda")
    import json
    (tmp_path / "isaacsim.json").write_text(json.dumps({
        "schema_version": "arx.isaacsim.scene.v1", "stage": "scene.usd",
        "articulation_prim": "/World/Robot", "target_prim": "/World/Target",
        "finger_prims": ["/World/FingerA", "/World/FingerB"],
        "task_object_prims": {"target": "/World/Target"},
        "gripper_reference_prim": "/World/Wrist",
        "joint_names": [f"j{i}" for i in range(14)],
        "camera_prims": {"front_rgb":"/World/front", "left_rgb":"/World/left", "right_rgb":"/World/right"},
        "particle_fluids": [{"system_prim":"/World/WaterSystem", "particles_prim":"/World/Water", "reset_file":"fluid/water_reset.npz"}],
    }))
    with pytest.raises(FileNotFoundError, match="water_reset.npz"):
        ArxIsaacSimEnv(prepared_scene_bundle=str(tmp_path), mapping_path=str(tmp_path/'mapping.json'), task_manifest=str(tmp_path/'task.yaml'))

def test_isaac_scene_manifest_validates(tmp_path):
    (tmp_path / "scene.usd").write_text("#usda")
    (tmp_path / "isaacsim.json").write_text(__import__('json').dumps({
        "schema_version": "arx.isaacsim.scene.v1", "stage": "scene.usd",
        "articulation_prim": "/World/ARX", "target_prim": "/World/Target", "finger_prims": ["/World/FingerA", "/World/FingerB"],
        "task_object_prims": {"target": "/World/Target"},
        "gripper_reference_prim": "/World/Wrist",
        "joint_names": [f"j{i}" for i in range(14)],
        "camera_prims": {"front_rgb":"/World/front", "left_rgb":"/World/left", "right_rgb":"/World/right"},
    }))
    assert load_isaac_scene(tmp_path / "isaacsim.json")["stage"].endswith("scene.usd")


def test_native_scene_accepts_existing_coupled_mapping(tmp_path):
    import json
    (tmp_path / 'scene.usdc').write_bytes(b'placeholder')
    mapping=[[] for _ in range(7)]+[f'right_joint{i}' for i in range(1,7)]+[['right_joint7','right_joint8']]
    (tmp_path / 'isaacsim.json').write_text(json.dumps({
        'schema_version':'arx.isaacsim.scene.v1','stage':'scene.usdc',
        'articulation_prim':'/World/Robot','target_prim':'/World/Tube',
        'task_object_prims':{'target':'/World/Tube'},
        'gripper_reference_prim':'/World/Wrist',
        'finger_prims':['/World/FingerA','/World/FingerB'],
        'joint_names':mapping,
        'camera_prims':{'front_rgb':'/World/front','left_rgb':'/World/left','right_rgb':'/World/right'},
    }))
    assert load_isaac_scene(tmp_path/'isaacsim.json')['joint_names']==mapping


def test_task_articulation_reset_restores_passive_hinge(tmp_path):
    from types import SimpleNamespace
    from robots.arx.isaacsim_environment import ArxIsaacSimEnv
    calls = {}
    def save(name):
        return lambda value: calls.__setitem__(name, np.asarray(value).copy())
    laptop = SimpleNamespace(dof_names=['lid_hinge'],
        set_world_pose=lambda **kwargs: calls.update(kwargs),
        set_linear_velocity=save('linear'), set_angular_velocity=save('angular'),
        set_joint_positions=save('joints'), set_joint_velocities=save('velocities'),
        get_joint_positions=lambda: calls['joints'])
    env = ArxIsaacSimEnv.__new__(ArxIsaacSimEnv)
    env._world = SimpleNamespace(reset=lambda: None, render=lambda: None,
                                 step=lambda **kwargs: None)
    env._objects = None
    env.root = tmp_path
    env.config = {'physics_dt': .01}
    env._particle_resets = []
    env._task_articulations = [(laptop, dict(prim_path='/World/laptop_base',
        position=[1,2,3], quaternion_wxyz=[1,0,0,0],
        initial_joint_positions={'lid_hinge': 1.6668143736669832}))]
    env._initial_native = np.zeros(2)
    robot_state = {"positions": np.zeros(2), "velocities": np.ones(2)}
    env._articulation = SimpleNamespace(
        set_joint_positions=lambda x: robot_state.__setitem__("positions", np.asarray(x).copy()),
        set_joint_velocities=lambda x: robot_state.__setitem__("velocities", np.asarray(x).copy()))
    env._set_targets = lambda x: None
    def settle():
        robot_state["positions"][:] = 0.25
    env._settle_task_objects = settle
    env.data = SimpleNamespace(time=1.)
    for _ in range(2):
        calls['joints'] = np.zeros(1)
        env._reset_native(0)
        np.testing.assert_allclose(calls['joints'], [1.6668143736669832])
        np.testing.assert_array_equal(calls['velocities'], [0.])
        np.testing.assert_array_equal(calls['linear'], [0.,0.,0.])
        np.testing.assert_array_equal(robot_state["positions"], [0., 0.])
        np.testing.assert_array_equal(robot_state["velocities"], [0., 0.])


def test_native_state_preserves_locked_channels_and_converts_coupled_fingers():
    from types import SimpleNamespace
    from robots.arx.isaacsim_environment import ArxIsaacSimEnv
    from robots.arx.mujoco_mapping import MujocoMapping
    env=ArxIsaacSimEnv.__new__(ArxIsaacSimEnv)
    start=np.array([.1,.2,.3,.4,.5,.6,-2.98,0,0,0,0,0,0,-3.4],dtype=np.float32)
    env.task=SimpleNamespace(start_state=start)
    env.mapping=MujocoMapping(joint_names=[[]]*7+[f'j{i}' for i in range(6)]+[['fa','fb']],actuator_names=[[]]*7+[f'a{i}' for i in range(6)]+[['aa','ab']])
    env._joint_indices=[[] for _ in range(7)]+[[i] for i in range(6)]+[[6,7]]
    env._articulation=SimpleNamespace(get_joint_positions=lambda:np.array([1,2,3,4,5,6,.022,.022]))
    state=env._state()
    np.testing.assert_array_equal(state[:7],start[:7])
    np.testing.assert_allclose(state[7:13],[1,2,3,4,5,6])
    assert state[13]==pytest.approx(-1.7)


@pytest.mark.parametrize('completed', [False, True])
def test_smoke_entrypoint_requires_completion_report(tmp_path, monkeypatch, completed):
    import json
    import sys
    import subprocess
    from scripts.deployment.run_arx_evolution_rollout import main
    monkeypatch.setenv('ARX_SIM_BACKEND', 'mujoco')
    output=tmp_path/'attempt'
    def worker(*args, **kwargs):
        output.mkdir()
        if completed:(output/'smoke_result.json').write_text(json.dumps({'status':'passed'}))
        return subprocess.CompletedProcess([],0)
    monkeypatch.setattr(subprocess,'run',worker)
    monkeypatch.setattr(sys,'argv',['rollout','--sim-backend','isaacsim','--smoke-scene',str(tmp_path),'--output',str(output)])
    assert main()==(0 if completed else 1)


def test_support_metric_detects_falling_but_ignores_axial_spin():
    from robots.arx.deployment.smoke import summarize_support
    def record(q):
        return {'physics_diagnostics': {'objects': {'tube': {
            'position': [0., 0., 0.], 'quaternion_wxyz': q}}}}
    initial = record([1., 0., 0., 0.])
    yaw = record([np.cos(.4), 0., 0., np.sin(.4)])
    tilt = record([np.cos(.15), np.sin(.15), 0., 0.])
    assert summarize_support(initial, [yaw])['tube']['max_axis_tilt_change_deg'] == pytest.approx(0.)
    assert summarize_support(initial, [tilt])['tube']['max_axis_tilt_change_deg'] == pytest.approx(np.degrees(.3))


def test_isaac_gpu_selection_translates_legacy_mask_to_host_index():
    from robots.arx.isaacsim_gpu import (configure_isaac_app_gpu,
                                         consume_isaac_gpu_selection)

    env = {
        "CUDA_VISIBLE_DEVICES": "5",
        "OMNI_KIT_ARGS": "--/renderer/multiGpu/enabled=false --/physics/cudaDevice=0",
    }
    selected = consume_isaac_gpu_selection(env)
    config = {"headless": True}
    configure_isaac_app_gpu(config, selected)
    assert selected == 5
    assert "CUDA_VISIBLE_DEVICES" not in env
    assert "--/physics/cudaDevice=5" in env["OMNI_KIT_ARGS"]
    assert "--/renderer/activeGpu=5" in env["OMNI_KIT_ARGS"]
    assert config == {"headless": True, "active_gpu": 5, "physics_gpu": 5, "multi_gpu": False}


def test_explicit_isaac_gpu_overrides_cuda_mask():
    from robots.arx.isaacsim_gpu import consume_isaac_gpu_selection

    env = {"ARX_ISAAC_GPU": "3", "CUDA_VISIBLE_DEVICES": "0"}
    assert consume_isaac_gpu_selection(env) == 3
    assert "CUDA_VISIBLE_DEVICES" not in env


def test_isaac_gpu_selection_keeps_particle_default_when_unset():
    from robots.arx.isaacsim_gpu import configure_isaac_app_gpu

    config = {"headless": True}
    configure_isaac_app_gpu(config, None, default_gpu=0)
    assert config == {"headless": True, "active_gpu": 0, "physics_gpu": 0, "multi_gpu": False}
