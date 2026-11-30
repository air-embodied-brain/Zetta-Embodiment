"""Round 2 uses observed panel clearance to prepare VLA's first stroke."""
from wipe_workflow.panel_clearance import factory_from

PARAMETERS = {
    "min_gap_m": .013,
    "max_gap_m": .034,
    "normal_speed_m_s": .005,
    "risk_gap_m": .016,
    "target_gap_m": .009,
}


def factory():
    return factory_from(PARAMETERS)
