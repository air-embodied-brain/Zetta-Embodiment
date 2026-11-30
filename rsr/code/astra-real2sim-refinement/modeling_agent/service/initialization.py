"""Bounded per-episode object translation; shared assets and robot resets stay fixed."""
from __future__ import annotations
import numpy as np

def translate_reset(state, qadr, link_index, offset, *, maximum_m=.004):
    offset = np.asarray(offset, dtype=float)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError("A finite three-dimensional translation is required")
    if abs(offset[2]) > 1e-12 or np.linalg.norm(offset) > maximum_m + 1e-12:
        raise ValueError("Translation exceeds the fixed tabletop uncertainty bound")
    result = {k: np.array(v, copy=True) for k, v in state.items()}
    result["initial_qpos"][qadr:qadr+3] += offset
    result["initial_position"][link_index] += offset
    validate_translation(state, result, qadr, link_index, maximum_m=maximum_m)
    return result

def validate_translation(source, candidate, qadr, link_index, *, maximum_m=.004):
    if source.keys() != candidate.keys():
        raise ValueError("Reset schema changed")
    for key in source:
        if source[key].shape != candidate[key].shape or source[key].dtype != candidate[key].dtype:
            raise ValueError("Reset shape or dtype changed")
        if key not in {"initial_qpos", "initial_position"}:
            if not np.array_equal(source[key], candidate[key], equal_nan=True):
                raise ValueError(f"Immutable reset field changed: {key}")
    delta = candidate["initial_qpos"][qadr:qadr+3] - source["initial_qpos"][qadr:qadr+3]
    if not np.isfinite(delta).all() or abs(delta[2]) > 1e-12 or np.linalg.norm(delta) > maximum_m + 1e-12:
        raise ValueError("Object translation exceeds the fixed tabletop uncertainty bound")
    for key, selection in (("initial_qpos", slice(qadr,qadr+3)), ("initial_position", link_index)):
        expected = np.array(source[key], copy=True)
        expected[selection] += delta
        if not np.allclose(expected, candidate[key], atol=1e-14, rtol=0, equal_nan=True):
            raise ValueError("Robot, another object, or inconsistent object reset changed")
    return delta
