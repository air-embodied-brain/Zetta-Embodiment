"""Candidate pre-Interaction face-alignment check."""
from wipe_workflow.adjustment import create

PARAMETERS = {
    "min_gap_m": 0.009,
    "max_gap_m": 0.027,
    "closing_speed_m_s": 0.008,
    "tilt_trigger_deg": 11.5,
    "tilt_target_deg": 5.0,
    "max_turn_deg": 5.4,
}


def factory():
    return create(PARAMETERS)
