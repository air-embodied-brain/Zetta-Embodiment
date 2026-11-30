"""Only qualify controller transitions and fresh measured state."""
from wipe_workflow.ink_sweep import factory_from

def factory():
    return factory_from({"entry_gap_min_m": .012, "entry_gap_max_m": .032,
                         "working_gap_m": -.003})
