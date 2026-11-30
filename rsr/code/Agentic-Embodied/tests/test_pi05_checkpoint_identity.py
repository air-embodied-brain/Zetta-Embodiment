import json
from pathlib import Path

import pytest

from robots.arx.pi05.checkpoint_identity import checkpoint_profile
from robots.arx.pi05.processing import Processing
from robots.arx.gateway.policy import Pi05Contract


def test_checkpoint_selection_and_identity(tmp_path):
    root = tmp_path/'export'
    (root/'assets/lift').mkdir(parents=True)
    (root/'params').mkdir()
    (root/'MODEL_INFO.json').write_text(json.dumps(dict(model='test-v4', architecture='pi05',
        state_dim=17, action_dim=16, action_horizon=50, fps=20)))
    stats = {'norm_stats': {key: {'q01': [0]*dim, 'q99': [1]*dim}
                           for key, dim in [('state',17), ('actions',16)]}}
    (root/'assets/lift/norm_stats.json').write_text(json.dumps(stats))
    (root/'params/_METADATA').write_text('parameters-v4')
    tokenizer = tmp_path/'tokenizer'
    tokenizer.write_text('tokenizer')
    template = json.loads(Path('robots/arx/pi05/profiles/lift_camera_baseline_v1/model_profile.json').read_text())
    profile = checkpoint_profile(root, tokenizer, template)
    assert profile['model'] == Processing(root).metadata()['model'] == 'test-v4'
    assert profile['norm_stats_sha256'] != template['norm_stats_sha256']
    assert profile['params_metadata_sha256'] != template['params_metadata_sha256']
    contract = {k:v for k,v in profile.items() if k not in ('profile_id','schema_version')}
    assert Pi05Contract(schema_version='arx.pi05.backend.v1', state_profile='test', **contract).model == 'test-v4'
    info = json.loads((root/'MODEL_INFO.json').read_text())
    info['state_dim'] = 18
    (root/'MODEL_INFO.json').write_text(json.dumps(info))
    with pytest.raises(ValueError, match='state_dim'):
        checkpoint_profile(root, tokenizer, template)
