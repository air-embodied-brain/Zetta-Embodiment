"""Verify elevated paper support against continuous collision hulls offline."""
import contextlib
import io
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.optimize import LinearConstraint, minimize
from scipy.spatial import ConvexHull


def upward_contact(upper, lower):
    if upper[:, 2].min() <= lower[:, 2].min() + .010:
        return None

    upper_planes = ConvexHull(upper).equations
    lower_planes = ConvexHull(lower).equations
    a, b = upper_planes[:, :3], lower_planes[:, :3]
    bounds = -np.r_[upper_planes[:, 3], lower_planes[:, 3]]
    joint = np.block([[a, np.zeros_like(a)], [np.zeros_like(b), b]])

    def difference(pair):
        return pair[:3] - pair[3:]

    def objective(pair):
        offset = difference(pair)
        return float(offset @ offset)

    def gradient(pair):
        offset = difference(pair)
        return np.r_[2 * offset, -2 * offset]

    solution = minimize(
        objective, np.r_[upper.mean(axis=0), lower.mean(axis=0)],
        jac=gradient, constraints=LinearConstraint(joint, -np.inf, bounds),
        method='SLSQP', options={'ftol': 1e-14, 'maxiter': 300},
    )
    if not solution.success or np.max(joint @ solution.x - bounds) > 1e-7:
        return None
    separation = difference(solution.x)
    gap = np.linalg.norm(separation)
    if not 1e-6 < gap <= .001:
        return None
    upward = separation[2] / gap
    if upward < .25 or solution.x[2] > np.quantile(upper[:, 2], .5):
        return None
    return {'gap_m': float(gap), 'normal_z': float(upward),
            'upper_contact_bin_m': solution.x[:3].tolist(),
            'lower_contact_bin_m': solution.x[3:].tolist()}


def verify():
    with contextlib.redirect_stdout(io.StringIO()):
        base = runpy.run_path(str(Path(__file__).with_name('verify.py')))
    result = base['result']
    hulls = base['hulls']
    papers = result['papers']
    result['vertex_support_deposited'] = result['deposited']
    result['support_check'] = 'original vertex evidence plus continuous convex-hull contact'
    for _ in papers:
        for upper, paper in papers.items():
            if paper['supported'] or not (paper['contained'] and paper['stable']):
                continue
            contacts = {}
            for lower, support in papers.items():
                if not support['supported']:
                    continue
                contact = upward_contact(hulls[upper], hulls[lower])
                if contact:
                    contacts[lower] = contact
            if contacts:
                paper['supported'] = True
                paper['supported_by'] = min(contacts, key=lambda name: contacts[name]['gap_m'])
                paper['hull_contacts'] = contacts

    result['deposited'] = sum(
        paper['contained'] and paper['stable'] and paper['supported']
        for paper in papers.values()
    )
    result['physical_pass'] = result['deposited'] == len(papers) and result['released_and_clear']
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    verify()
