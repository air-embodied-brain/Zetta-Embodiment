import pytest

from robots.arx.arm_control import calibration_arm_control, resolve_arm_control


def test_calibration_defaults_survive_preparation_and_runtime(monkeypatch):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / 'scripts/deployment/prepare_native_portable_scene.py'
    spec = importlib.util.spec_from_file_location('prepare_native_arm_control', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    settings = dict(stiffness_scale=4., damping_scale=2., effort_scale=1.,
                    response_speed=2., direct_targets=False)
    scene = module.apply_calibrated_arm_control({}, {'robot': {'isaacsim_arm_control': settings}})
    assert resolve_arm_control(scene, {}) == settings
    assert resolve_arm_control(scene, {'ARX_ISAAC_ARM_STIFFNESS_SCALE': '1'}) == {
        **settings, 'stiffness_scale': 1.}
    assert resolve_arm_control(scene, {'ARX_ARM_DIRECT_TARGETS': '1'})['direct_targets']
    assert not resolve_arm_control(scene, {'ARX_ARM_DIRECT_TARGETS': '0'})['direct_targets']


def test_legacy_calibration_and_scene_keep_original_settings():
    assert calibration_arm_control({}) == resolve_arm_control({}, {})
    assert resolve_arm_control({}, {})['response_speed'] == 1


@pytest.mark.parametrize('settings', [
    {'stiffness_scale': 0}, {'damping_scale': float('nan')},
    {'response_speed': -1}, {'effort_scale': True},
    {'direct_targets': 'false'}, {'stiffnes_scale': 4},
])
def test_bad_calibration_control_is_rejected(settings):
    with pytest.raises(ValueError, match='arm_control'):
        calibration_arm_control({'robot': {'isaacsim_arm_control': settings}})
