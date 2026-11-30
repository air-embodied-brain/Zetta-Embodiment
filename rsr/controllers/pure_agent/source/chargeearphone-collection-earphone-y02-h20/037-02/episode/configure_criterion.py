import json
from pathlib import Path

root = Path(__file__).resolve().parent
path = root / "task.yaml"
task = json.loads(path.read_text())
task["instruction"] = (root / "TASK.md").read_text().strip()
task["max_steps"] = None
task["success"] = {
    "evaluator": "charge_earphone_progress_v1",
    "parameters": {
        "charger_prim": "/PlacedRobot/Bodies/wireless_charger",
        "earphone_prim": "/PlacedRobot/Bodies/earphone",
        "lift_m": 0.035,
        "target_x_m": 0.038,
        "target_x_tolerance_m": 0.012,
        "target_y_min_m": -0.024,
        "target_y_max_m": 0.006,
        "case_half_height_m": 0.026,
        "bottom_min_m": 0.013,
        "bottom_max_m": 0.027,
        "top_max_m": 0.078,
        "up_cos_min": 0.88,
        "minimum_contact_points": 2,
        "linear_speed_max_m_s": 0.010,
        "angular_speed_max_rad_s": 0.10,
        "still_seconds": 1.0,
    },
}
path.write_text(json.dumps(task, indent=2) + "\n")
