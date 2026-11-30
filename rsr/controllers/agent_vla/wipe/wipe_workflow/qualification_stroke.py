"""Check stock tool tracking of a measured continuous stroke path."""
from wipe_workflow.stroke_sweep import factory_from

def factory():
    return factory_from({"entry_gap_min_m": .012, "entry_gap_max_m": .032,
                         "working_gap_m": -.003})
