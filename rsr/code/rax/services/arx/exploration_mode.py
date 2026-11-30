"""Exploration learning mode; source metadata only, never demonstration replay."""
from pathlib import Path

def selection(mode='manual', demo_path=None):
    if mode not in ('manual', 'demo'):
        raise ValueError('Exploration mode must be manual or demo')
    if mode == 'manual':
        if demo_path:
            raise ValueError('--demo is only valid with --mode demo')
        return {'mode': 'manual', 'demo_path': None}
    if not isinstance(demo_path, str) or not demo_path.strip():
        raise ValueError('Demo mode requires --demo with an absolute H20 file or directory')
    path = Path(demo_path)
    if not path.is_absolute():
        raise ValueError('Demonstration path must be absolute on H20')
    path = path.resolve(strict=True)
    if not (path.is_file() or path.is_dir()):
        raise ValueError('Demonstration source must be a regular file or directory')
    # Verify readability without loading media or guessing its layout.
    if path.is_file():
        with path.open('rb') as stream: stream.read(1)
    else:
        with __import__('os').scandir(path) as entries: next(entries, None)
    return {'mode': 'demo', 'demo_path': str(path)}

def from_config(config):
    return config.backend_options.get('exploration', {'mode':'manual', 'demo_path':None})
