import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


def test_rerun_prepares_sealed_copy_without_changing_original(tmp_path, monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / 'scripts/deployment'
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location('rerun_native_scene_sweep', scripts/'rerun_native_scene_sweep.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    variant = tmp_path/'variant_0000'
    bundle = variant/'episode_000000'
    bundle.mkdir(parents=True)
    for name in ('scene.xml', 'scene.usd', 'mapping.json', 'task.yaml'):
        (bundle/name).write_text('{}')
    (bundle/'isaacsim.json').write_text(json.dumps({'stage': 'scene.usd'}))
    (bundle/'pi05_execution.json').write_text(json.dumps({
        'simulator_files_sha256': {'isaacsim.json': 'old', 'scene.usd': 'old'}}))
    (bundle/'pi05_backend.json').write_text(json.dumps({'execution_config': 'pi05_execution.json'}))
    (variant/'trial.json').write_text(json.dumps({
        'environment': {'scene': str(bundle)}, 'vla': {'port': 16100}, 'gateway': {'port': 19100}}))
    original = {p: p.read_bytes() for p in variant.rglob('*') if p.is_file()}
    calibration = tmp_path/'calibration.json'
    calibration.write_text(json.dumps({'robot': {'isaacsim_arm_control': {
        'stiffness_scale': 4., 'damping_scale': 2., 'response_speed': 2.}}}))
    job = module.prepare_variant(variant, 'rollout004', calibration)
    inputs = Path(job['inputs']); copied = inputs/'episode_000000'
    assert all(p.read_bytes() == data for p, data in original.items())
    scene = json.loads((copied/'isaacsim.json').read_text())
    assert scene['arm_control']['stiffness_scale'] == 4
    assert not scene['arm_control']['direct_targets']
    trial = json.loads((inputs/'trial.json').read_text())
    assert trial['environment']['scene'] == str(copied)
    execution = json.loads((copied/'pi05_execution.json').read_text())
    assert execution['simulator_files_sha256']['isaacsim.json'] == hashlib.sha256((copied/'isaacsim.json').read_bytes()).hexdigest()
    backend = json.loads((copied/'pi05_backend.json').read_text())
    assert backend['execution_config_sha256'] == hashlib.sha256((copied/'pi05_execution.json').read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):
        module.prepare_variant(variant, 'rollout004', calibration)
