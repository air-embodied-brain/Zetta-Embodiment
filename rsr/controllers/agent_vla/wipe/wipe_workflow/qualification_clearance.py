"""Verify closed-loop correction authority only, with no use of task outcome."""
from wipe_workflow.panel_clearance import factory_from

def factory():
    return factory_from({"min_gap_m": .013, "max_gap_m": .034,
                         "risk_gap_m": .016, "normal_speed_m_s": .005,
                         "target_gap_m": .009})
