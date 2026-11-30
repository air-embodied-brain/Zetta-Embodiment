"""Follow coverage-efficient straight strokes over the measured ink."""
from wipe_workflow.stroke_sweep import factory_from

PARAMETERS = {"entry_gap_min_m": .012, "entry_gap_max_m": .032, "working_gap_m": -.003}


def factory():
    return factory_from(PARAMETERS)
