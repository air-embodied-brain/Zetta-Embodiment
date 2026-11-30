"""Wipe live ink under one takeover with a wider entry cue and conditional leveling."""
from wipe_workflow import ink_sweep
from wipe_workflow.adaptive_takeover import factory_from

PARAMETERS = {
    "entry_gap_min_m": .012,
    "entry_gap_max_m": .032,
    "outer_gap_m": .044,
    "outer_dwell_s": .25,
    "outer_ink_distance_m": .070,
    "working_gap_m": -.003,
    "level_trigger_deg": 15.,
    "level_target_deg": 11.,
}


def factory():
    return factory_from(ink_sweep, PARAMETERS)
