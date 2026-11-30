"""Local checkpoint identity, shared by preparation and policy serving."""
import hashlib
import json
from pathlib import Path


def model_name(checkpoint):
    root = Path(checkpoint).resolve()
    info = root / 'MODEL_INFO.json'
    name = json.loads(info.read_text())['model'] if info.exists() else root.name
    if not isinstance(name, str) or not name.strip():
        raise ValueError('checkpoint requires a nonempty model identity')
    return name


def rtc_profile(checkpoint):
    info_path = Path(checkpoint).resolve() / 'MODEL_INFO.json'
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    enabled = info.get('rtc_trained', False) is True
    maximum = info.get('rtc_training_max_delay', 0) if enabled else 0
    if type(maximum) is not int or not 0 <= maximum < 50:
        raise ValueError('checkpoint has an invalid RTC trained-delay limit')
    return enabled, maximum


def checkpoint_profile(checkpoint, tokenizer, template):
    root = Path(checkpoint).resolve(strict=True)
    info_path = root / 'MODEL_INFO.json'
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    for key, expected in {'architecture': 'pi05', 'state_dim': 17, 'action_dim': 16,
                          'action_horizon': 50, 'fps': 20}.items():
        if info_path.exists() and info.get(key) != expected:
            raise ValueError(f'unsupported checkpoint {key}: {info.get(key)!r}')
    from .processing import Processing
    Processing(root)  # Validate normalization dimensions and finite ranges.
    profile = dict(template)
    profile.update(model=model_name(root), profile_id=model_name(root))
    profile['rtc_enabled'], profile['rtc_training_max_delay'] = rtc_profile(root)
    for key, path in [('norm_stats_sha256', root/'assets/lift/norm_stats.json'),
                      ('params_metadata_sha256', root/'params/_METADATA'),
                      ('tokenizer_sha256', Path(tokenizer))]:
        profile[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    if not info_path.exists() and any(profile[k] != template[k] for k in
            ('norm_stats_sha256', 'params_metadata_sha256')):
        raise ValueError('non-legacy checkpoint requires MODEL_INFO.json')
    return profile
