"""Check that the draft controller can physically erase ink via stock moves."""
from wipe_workflow.drafts.ink_sweep import factory_from

def factory():
    return factory_from({"entry_gap_min_m": .012, "entry_gap_max_m": .032,
                         "working_gap_m": -.003})
