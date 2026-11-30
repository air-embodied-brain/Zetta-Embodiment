from robots.arx.physics_contract import (
    ROBOT_PHYSICS_DEFAULTS,
    calibration_robot_physics,
)


def test_lift_physics_contract_matches_documented_drive_values():
    assert ROBOT_PHYSICS_DEFAULTS["angular_drive"] == {
        "stiffness_per_degree": 3000.0,
        "damping_per_degree_s": 70.0,
        "passive_damping": 0.2,
        "max_effort_Nm": 100.0,
    }
    assert ROBOT_PHYSICS_DEFAULTS["finger_drive"] == {
        "stiffness_N_m": 4000.0,
        "damping_N_s_m": 6.0,
        "passive_damping": 1.0,
        "max_effort_N": 4.0,
    }
    assert ROBOT_PHYSICS_DEFAULTS["gravity_compensation"] is True


def test_calibration_maps_previous_contract_to_current_physics_defaults():
    previous = {
        "schema_version": "arx.lift.physics.v1",
        "angular_drive": {
            "stiffness_per_degree": 800.0,
            "damping_per_degree_s": 70.0,
            "max_effort_Nm": 2000.0,
        },
        "finger_drive": {
            "stiffness_N_m": 2500.0,
            "damping_N_s_m": 70.0,
            "max_effort_N": 2000.0,
        },
        "lift_drive": {
            "stiffness_N_m": 800.0,
            "damping_N_s_m": 70.0,
            "max_effort_N": 2000.0,
            "support_effort_N": 436.15590230083495,
            "lifted_mass_kg": 44.46033751964569,
        },
        "rigid_body": {
            "linear_damping": 0.15,
            "angular_damping": 0.15,
            "max_depenetration_velocity_m_s": 3.0,
            "solver_position_iterations": 16,
            "solver_velocity_iterations": 4,
        },
        "articulation": {
            "self_collision": False,
            "solver_position_iterations": 16,
            "solver_velocity_iterations": 4,
        },
        "contact": {"offset_m": 0.001, "rest_offset_m": 0.0},
        "robot_material": {
            "static_friction": 0.7,
            "dynamic_friction": 0.7,
            "restitution": 0.0,
        },
    }
    result = calibration_robot_physics({"robot": {"isaacsim_physics": previous}})
    assert result == ROBOT_PHYSICS_DEFAULTS
