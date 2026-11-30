"""Scene binding, 20 Hz timing, and the private EEF-to-joint planner boundary."""
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pytest

from robots.arx.gateway.backend import DirectBackend, PolicyObservation
from robots.arx.gateway.policy import load_policy_contract, make_predictor
from robots.arx.pi05.execution import load_execution, timing_steps, JointPredictor
from scripts.deployment.prepare_arx_pi05_execution import prepare


def configured(tmp_path):
    scene=tmp_path/'scene';scene.mkdir()
    links=[dict(position=[0.,0.,.1],quaternion=[1.,0.,0.,0.],axis=axis,limits=[-3.,3.])
           for axis in ([0.,0.,1.],[0.,1.,0.],[1.,0.,0.])*2]
    (scene/'pi05_scene_derivation.json').write_text(json.dumps(dict(arms={s:dict(links=links) for s in ('left','right')})))
    task=json.loads((Path(__file__).resolve().parents[1]/'robots/arx/manifests/pickup_test_tube.yaml').read_text())
    task['control'].update(lock_left_arm=False,zero_left_model_state=False,gripper_command_offsets=[0.,0.])
    task['start_state']=[0.]*14
    (scene/'task.yaml').write_text(json.dumps(task))
    names=[f'{side}_joint{i}' for side in ('left','right') for i in range(1,8)]
    names[6]=['left_joint7','left_joint8'];names[13]=['right_joint7','right_joint8']
    (scene/'mapping.json').write_text(json.dumps(dict(schema_version=2,joint_names=names,actuator_names=names)))
    for name in ('metadata.json','model.mjb','reset_state.npz','scene.xml','scene.usd','isaacsim.json'):
        (scene/name).write_text('synthetic')
    path=prepare(scene,tmp_path/'config')
    contract=load_policy_contract(path)
    return scene,contract,load_execution(contract)


def test_exact_timing_and_nondivisible_source():
    assert timing_steps(20,60,1/600)==(3,10)
    assert timing_steps(15,60,1/600)==(4,10)
    for values in ((20,60,.002),(19,60,1/600),(0,60,.001),(20,float('nan'),.001)):
        with pytest.raises(ValueError):timing_steps(*values)


def test_scene_binding_and_joint_execution_opt_in(tmp_path):
    scene,c,e=configured(tmp_path)
    assert Path(c.execution_config).is_absolute()
    assert e.environment_options(scene,scene/'mapping.json',scene/'task.yaml','mujoco')==dict(policy_hz=20,command_hz=60)
    assert isinstance(make_predictor(contract=c,execution=e,host='localhost',port=5582,
                                    task=object(),timeout_s=1),JointPredictor)
    (scene/'model.mjb').write_text('changed')
    with pytest.raises(ValueError,match='digest mismatch'):
        e.environment_options(scene,scene/'mapping.json',scene/'task.yaml','mujoco')


def test_execution_configuration_digest_is_enforced(tmp_path):
    _,contract,_=configured(tmp_path)
    path=Path(contract.execution_config)
    path.write_text(path.read_text()+'\n')
    with pytest.raises(ValueError,match='configuration digest mismatch'):
        load_execution(contract)


def test_native_state_roundoff_and_filter_time_constants(tmp_path):
    from robots.arx.contracts import load_task_manifest
    scene,c,e=configured(tmp_path)
    state=np.zeros(14);state[[6,13]]=np.float32(-3.4)
    result=e.model_state(state)
    np.testing.assert_allclose(result[[6,13,14,15,16]],[5,5,0,0,0])
    state[6]=-.0-3.401
    with pytest.raises(ValueError,match='measured channel'):e.model_state(state)
    env=SimpleNamespace(task=load_task_manifest(scene/'task.yaml'))
    original=env.task.control
    e.configure_environment(env)
    assert (1-env.task.control.arm_filter_alpha)**20==pytest.approx((1-original.arm_filter_alpha)**15)
    assert env.task.control.max_joint_step*20==pytest.approx(original.max_joint_step*15)


def test_faster_arm_response_preserves_grippers(tmp_path, monkeypatch):
    from robots.arx.contracts import load_task_manifest
    scene, _, execution = configured(tmp_path)
    env = SimpleNamespace(task=load_task_manifest(scene/'task.yaml'))
    original = env.task.control
    monkeypatch.setenv('ARX_ARM_RESPONSE_SPEED', '2')
    execution.configure_environment(env)
    control = env.task.control
    assert (1-control.arm_filter_alpha)**20 == pytest.approx((1-original.arm_filter_alpha)**30)
    assert control.max_joint_step*20 == pytest.approx(original.max_joint_step*30)
    assert (1-control.gripper_filter_alpha)**20 == pytest.approx((1-original.gripper_filter_alpha)**15)
    assert control.max_gripper_step*20 == pytest.approx(original.max_gripper_step*15)


def test_direct_arm_targets_preserve_grippers_and_jump_guard(tmp_path, monkeypatch):
    from robots.arx.contracts import load_task_manifest
    from robots.arx.control import ActionProcessor
    scene, _, execution = configured(tmp_path)
    env = SimpleNamespace(task=load_task_manifest(scene/'task.yaml'))
    original = env.task.control
    monkeypatch.setenv('ARX_ARM_DIRECT_TARGETS', '1')
    execution.configure_environment(env)
    control = env.task.control
    assert control.arm_filter_alpha == 1
    assert control.max_joint_step == 0
    assert control.max_joint_delta == original.max_joint_delta
    assert (1-control.gripper_filter_alpha)**20 == pytest.approx((1-original.gripper_filter_alpha)**15)
    processor = ActionProcessor(env.task, env.task.start_state)
    target = np.array(env.task.start_state)
    target[8] += 0.05
    command, _ = processor.process(target)
    assert command[8] == pytest.approx(target[8])
    target[8] += control.max_joint_delta + 0.1
    with pytest.raises(RuntimeError, match='unsafe arm command jump'):
        processor.process(target)


def test_scene_response_default_matches_explicit_rollout002_override(tmp_path, monkeypatch):
    from robots.arx.contracts import load_task_manifest
    from robots.arx.arm_control import ARM_CONTROL_ENV
    scene, _, execution = configured(tmp_path)
    for variable in ARM_CONTROL_ENV.values():
        monkeypatch.delenv(variable, raising=False)
    default_env = SimpleNamespace(task=load_task_manifest(scene/'task.yaml'),
                                 config={'arm_control': {'response_speed': 2}})
    override_env = SimpleNamespace(task=load_task_manifest(scene/'task.yaml'))
    execution.configure_environment(default_env)
    monkeypatch.setenv('ARX_ARM_RESPONSE_SPEED', '2')
    execution.configure_environment(override_env)
    assert default_env.task.control == override_env.task.control


def test_joint_boundary_and_atomic_rejection_evidence(tmp_path):
    from robots.arx.cosmos_edge_client import Prediction
    _,c,e=configured(tmp_path)
    e.write_manifest(tmp_path/'private')
    state=np.zeros(14);state[[6,13]]=-1.7
    actions=np.tile([0.,0.,.6,1.,0.,0.,0.,2.5]*2,(50,1))
    observation=PolicyObservation({},state,e.model_state(state),c.state_profile)
    predictor=JointPredictor(lambda _, **kwargs:Prediction(actions,{'fixture':True},.1),e)
    result=predictor(observation)
    np.testing.assert_allclose(result,np.tile(state,(50,1)),atol=1e-6)
    actions[-1,0]=100
    with pytest.raises(ValueError):predictor(observation)
    rows=[json.loads(line) for line in (tmp_path/'private/pi05_predictions.jsonl').read_text().splitlines()]
    assert [row['status'] for row in rows]==['converted','rejected']


def test_backend_step_checks_elapsed_simulation_time():
    backend=DirectBackend.__new__(DirectBackend)
    backend.policy_execution=SimpleNamespace(config=SimpleNamespace(policy_hz=20))
    def step(_):
        backend.env.data.time+=1/15
        return {},0,False,False,{}
    backend.env=SimpleNamespace(data=SimpleNamespace(time=0.),step=step)
    with pytest.raises(RuntimeError,match='50 ms'):backend.step(np.zeros(14))


def test_recovery_speed_uses_selected_sample_rate():
    from robots.arx.gateway.motion import CommandKinematics
    # Inspect planned duration using stationary FK/IK and a slow translation.
    kin=CommandKinematics.__new__(CommandKinematics)
    kin.fk=lambda q:(np.zeros(3),np.eye(3),None)
    kin.solve=lambda q,p,r:q
    args=SimpleNamespace(delta_xyz_m=[.004,0.,0.],delta_rotvec_rad=[0.,0.,0.],
                         frame='world',speed_m_s=.004)
    assert len(kin.plan(np.zeros(14),args,policy_hz=15,settling_steps=15))==30
    assert len(kin.plan(np.zeros(14),args,policy_hz=20,settling_steps=20))==40
