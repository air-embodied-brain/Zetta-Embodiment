"""Operator runtime defaults for fresh local SSH exploration projects."""
import json
from pathlib import Path


def zeva_config(root, explicit=None, saved=None):
    if explicit is not None:
        return explicit
    path = Path(root) / 'harness/runtime.json'
    if path.exists():
        settings = json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(settings, dict) or set(settings) - {'zeva_config'}:
            raise ValueError('harness/runtime.json accepts only zeva_config')
        value = settings.get('zeva_config')
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError('zeva_config must be an H20 JSON path or null')
        if 'zeva_config' in settings:
            return value
    return (saved or {}).get('zeva_config', '/opt/zetta-rsr/code/rax/config/zeva.json')
