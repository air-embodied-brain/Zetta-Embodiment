"""Small, deterministic Codex configuration writer."""
import json
from pathlib import Path
import tomllib


def subagent_settings(cap):
    return {'features': {'multi_agent': bool(cap), 'multi_agent_v2': bool(cap)},
            **({'agents': {'enabled': True, 'max_concurrent_threads_per_session': cap}} if cap else {})}


def write_config(path, values):
    def enc(v):
        if isinstance(v, str): return json.dumps(v)
        if isinstance(v, bool): return 'true' if v else 'false'
        if isinstance(v, (int, float)): return json.dumps(v, allow_nan=False)
        if isinstance(v, list): return '[' + ', '.join(enc(x) for x in v) + ']'
        if isinstance(v, dict): return '{' + ', '.join(enc(str(k)) + ' = ' + enc(x) for k, x in v.items()) + '}'
        raise ValueError(type(v).__name__)
    data = ''.join(f'{enc(k)} = {enc(v)}\n' for k, v in values.items())
    tomllib.loads(data)
    path = Path(path); temp = path.with_name('.' + path.name + '.tmp')
    temp.write_text(data); temp.chmod(0o600); temp.replace(path)
