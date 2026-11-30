"""Plan a short board-plane stroke accounting for the brush footprint."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Stroke:
    start_yz: np.ndarray
    end_yz: np.ndarray
    length: float
    expected_pixels: int


def choose_stroke(cells, counts, current_yz, radius=.016):
    if len(cells) == 0:
        raise ValueError("no measured ink cells")
    best = None
    best_score = -np.inf
    samples = np.arange(8) * np.pi / 8
    for angle in samples:
        axis = np.array([np.cos(angle), np.sin(angle)])
        lateral = np.array([-axis[1], axis[0]])
        forward = cells @ axis
        across = cells @ lateral
        for strip in np.unique(across.round(3)):
            members = np.flatnonzero(np.abs(across - strip) <= radius)
            if not len(members):
                continue
            members = members[np.argsort(forward[members])]
            # Split separated clusters along the strip to avoid long blank transits
            # inside an otherwise local pass.
            splits = np.where(np.diff(forward[members]) > .050)[0] + 1
            for group in np.split(members, splits):
                mass = int(counts[group].sum())
                p = forward[group[0]] - .008
                q = forward[group[-1]] + .008
                a, b = p*axis + strip*lateral, q*axis + strip*lateral
                to_a, to_b = np.linalg.norm(a-current_yz), np.linalg.norm(b-current_yz)
                if to_b < to_a:
                    a, b = b, a
                travel = min(to_a, to_b) + q-p
                value = mass / (travel + .045)
                if value > best_score:
                    best_score = value
                    best = Stroke(a, b, float(q-p), mass)
    assert best is not None
    return best


def footprint_mass(stroke, cells, counts, radius=.017):
    """Estimate whether a previously selected stroke still reaches live ink."""
    along = stroke.end_yz - stroke.start_yz
    length_squared = float(along @ along)
    if length_squared == 0:
        return 0
    d = cells - stroke.start_yz
    coefficient = np.clip(d @ along / length_squared, 0., 1.)
    distance = np.linalg.norm(d - coefficient[:, None]*along, axis=1)
    return int(counts[distance <= radius].sum())
