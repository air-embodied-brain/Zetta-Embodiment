"""Geometric parameterization helpers that preserve compiled visual centres."""
from __future__ import annotations
import numpy as np

CANDIDATE_SCHEMA = "centered_label_extent_v2"

def recenter_visual_geoms(root, baseline, resized, offsets, radial_scales=None):
    """Offset centres in body Z after mesh resizing, independent of mesh origin."""
    radial_scales = radial_scales or {}
    wanted = {}
    nodes = {node.get("name"): node for node in root.findall(".//geom")}
    for name, offset in offsets.items():
        old_id, new_id = baseline.geom(name).id, resized.geom(name).id
        if resized.geom_contype[new_id] or resized.geom_conaffinity[new_id]:
            raise ValueError("Only collision-disabled visual geoms may be recentered")
        centre = baseline.geom_pos[old_id].copy()
        centre[:2] *= radial_scales.get(name, 1.)
        centre[2] += offset
        node = nodes[name]
        current = np.fromstring(node.get("pos", "0 0 0"), sep=" ")
        node.set("pos", " ".join(format(float(x), ".17g")
            for x in current + centre - resized.geom_pos[new_id]))
        wanted[name] = centre
    return wanted
