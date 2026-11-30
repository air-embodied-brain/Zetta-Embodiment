"""Validate optional portable particle-fluid reset payloads (no Isaac required)."""
import json
from pathlib import Path
import numpy as np

def load_particle_fluids(root):
    root = Path(root).resolve()
    config = json.loads((root / 'isaacsim.json').read_text())
    entries = config.get('particle_fluids', [])
    if not isinstance(entries, list):
        raise ValueError('particle_fluids must be a list')
    result = []
    seen = set()
    for entry in entries:
        for key in ('system_prim', 'particles_prim'):
            p = entry[key]
            if not isinstance(p, str) or not p.startswith('/') or '..' in p.split('/'):
                raise ValueError(f'Invalid absolute prim path: {p}')
        if entry['particles_prim'] in seen:
            raise ValueError('Duplicate particle set')
        seen.add(entry['particles_prim'])
        relative = Path(entry['reset_file'])
        path = (root / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(root):
            raise ValueError('Reset file escapes bundle')
        with np.load(path, allow_pickle=False) as state:
            positions = state['positions'].copy()
            velocities = state['velocities'].copy()
        for array in (positions, velocities):
            if array.dtype.kind != 'f' or array.ndim != 2 or array.shape[1] != 3 or not len(array) or not np.isfinite(array).all():
                raise ValueError('Particle state must be finite nonempty float Nx3')
        if positions.shape != velocities.shape:
            raise ValueError('Particle position/velocity counts differ')
        result.append((entry, positions, velocities))
    return result

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    args = parser.parse_args()
    print(json.dumps({'payloads_valid': True, 'native_simulation_validated': False,
                      'particle_counts': [len(p) for _, p, _ in load_particle_fluids(args.bundle)]}))
