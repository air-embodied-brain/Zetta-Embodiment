"""Keep bare bin-floor depth out of native controller paper counts."""
import importlib.util
import json
from pathlib import Path

import numpy as np

from api.runtime import Context

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('native_r06', ROOT / 'code/dumptrash_native_r06/controller.py')
r06 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r06)


class FloorFilteredTrial(r06.r04.ReconciledTrial):
    def bin_observation(self, expected):
        marks = self.point(
            'left_rgb',
            'Inspect only the opening of the black floor bin. Mark one interior point on the raised surface '
            'of each visibly distinct crumpled paper, including partly occluded papers. Exclude the flat bin '
            'floor and the black rim. Never guess a fully occluded piece, and return no points when empty.',
            {'papers': ('separate raised crumpled paper surfaces inside the bin, one interior point each', 3)},
        )
        surfaces = []
        rejected_floor = []
        for pixel in marks['papers']:
            try:
                point = self.depth('left_rgb', [pixel])[0]
            except r06.r04.Checkpoint:
                continue
            if np.linalg.norm(point[:2] - self.bin[:2]) >= .116:
                continue
            below_rim = self.bin[2] - point[2]
            # The standard bin floor is about 30 cm below the measured opening.
            # Require positive paper height above it, with margin for depth error.
            if .292 <= below_rim < .32:
                rejected_floor.append(point.tolist())
            elif .085 < below_rim < .292 and r06.r04.distinct(surfaces, point, .027):
                surfaces.append(point)
        self.record(
            'bin_observation', expected=expected, observed=len(surfaces),
            surfaces=[point.tolist() for point in surfaces], rejected_floor=rejected_floor,
        )
        return surfaces


if __name__ == '__main__':
    r06.vlm._transient_provider_error = r06.transient_provider_error
    with Context() as ctx:
        trial = FloorFilteredTrial(ctx)
        try:
            trial.run_all()
        except (r06.r04.Checkpoint, RuntimeError) as error:
            trial.record('needs_agent', reason=str(error))
        finally:
            trial.record('usage', **r06.vlm.usage())
            ctx.write_text('output/native-controller-report.json', json.dumps(trial.report, indent=2))
