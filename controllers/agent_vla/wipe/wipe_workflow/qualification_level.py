"""Qualify pre-stroke leveling within closed-loop controller ownership."""
from wipe_workflow import ink_sweep
from wipe_workflow.drafts.align_then_sweep import take_with_leveling

def factory():
    return take_with_leveling(ink_sweep, {"entry_gap_min_m": .012, "entry_gap_max_m": .032,
        "working_gap_m": -.003, "level_trigger_deg": 16., "level_target_deg": 11.})
