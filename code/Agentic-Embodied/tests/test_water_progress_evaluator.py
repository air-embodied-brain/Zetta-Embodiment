import numpy as np

from robots.arx.evaluators import PenRackProgressEvaluator, WaterPourProgressEvaluator


def _evaluator():
    return WaterPourProgressEvaluator({
        'kettle_lift_m': 0.05,
        'fluid_fraction_in_cup': 2 / 3,
        'cup_upright_tolerance_deg': 10,
        'cup_lift_m': 0.05,
        'cup_inside_floor_z_m': 0.0,
        'cup_inside_wall_z_m': 0.003,
        'cup_inside_rim_z_m': 0.1065435,
        'cup_inside_floor_radius_m': 0.0253123,
        'cup_inside_wall_radius_m': 0.0223123,
        'cup_inside_rim_radius_m': 0.035942,
    })


def test_water_progress_milestones_are_independent_and_sticky():
    evaluator = _evaluator()
    evaluator.reset(0.4, 0.3)

    first = evaluator.evaluate(kettle_z=0.45, cup_z=0.3,
                               fluid_fraction=0.0, cup_upright=False)
    assert first.criteria['kettle_lifted_5cm']['achieved']
    assert not first.criteria['fluid_in_cup_and_cup_upright']['achieved']
    assert not first.criteria['cup_lifted_5cm']['achieved']
    assert first.progress == 1 / 3

    second = evaluator.evaluate(kettle_z=0.4, cup_z=0.3,
                                fluid_fraction=2 / 3, cup_upright=True)
    assert second.criteria['kettle_lifted_5cm']['achieved']
    assert second.criteria['fluid_in_cup_and_cup_upright']['achieved']
    assert not second.criteria['cup_lifted_5cm']['achieved']
    assert second.progress == 2 / 3

    final = evaluator.evaluate(kettle_z=0.4, cup_z=0.35,
                               fluid_fraction=0.0, cup_upright=False)
    assert final.success
    assert all(value['achieved'] for value in final.criteria.values())
    assert not final.criteria['fluid_in_cup_and_cup_upright']['current']


def test_fluid_fraction_uses_tapered_cup_interior():
    evaluator = _evaluator()
    points = np.array([
        [0.0, 0.0, 0.01],
        [0.03, 0.0, 0.09],
        [0.04, 0.0, 0.09],
        [0.0, 0.0, 0.11],
    ])

    assert evaluator.fluid_fraction_in_cup(points) == 0.5


def test_pen_rack_progress_requires_lift_then_one_second_stable_contact():
    evaluator = PenRackProgressEvaluator({
        'lift_height_m': 0.05,
        'min_rack_contact_points': 2,
        'still_seconds': 1.0,
        'max_linear_speed_m_s': 0.01,
        'max_angular_speed_rad_s': 0.1,
    }, physics_dt=0.01)
    evaluator.reset(0.4)
    lifted = evaluator.evaluate(pen_z=0.45, rack_contact_points=0,
                                linear_speed=0.0, angular_speed=0.0)
    assert lifted.criteria['pen_lifted_5cm']['achieved']
    assert not lifted.success

    for _ in range(99):
        progress = evaluator.evaluate(pen_z=0.45, rack_contact_points=2,
                                      linear_speed=0.005, angular_speed=0.05)
    assert not progress.success
    final = evaluator.evaluate(pen_z=0.45, rack_contact_points=2,
                               linear_speed=0.005, angular_speed=0.05)
    assert final.success
    assert final.criteria['pen_rack_contact_and_still_1s']['achieved']


def test_spill_limit_is_strict_and_revokes_pour_progress():
    e = _evaluator()
    e.fluid_fraction = .40
    e.max_spilled_fraction = .05
    def run(fraction, spill, cup=.0):
        return e.evaluate(kettle_z=.06, cup_z=cup, fluid_fraction=fraction,
                          cup_upright=True, spilled_fraction=spill)

    key = "fluid_in_cup_and_cup_upright"
    assert not run(.399, .049).criteria[key]["achieved"]
    assert run(.40, .049).criteria[key]["achieved"]
    score = run(.42, .05, .05)
    assert not score.success and not score.criteria[key]["achieved"]


def test_spill_tracks_unique_particles_outside_cup_over_dwell():
    e = _evaluator()
    points = np.array([[0., 0., .01], [.3, 0., .01], [.3, 0., .3]])
    heights = np.array([.81, .805, .805])
    def sample(now):
        return e.spilled_fraction(points, heights, .8, now, .012, .1,
                                  inside_kettle=np.array([False, False, True]))

    assert sample(0.) == 0
    assert sample(.05) == 0
    assert sample(.1) == 1 / 3
    heights[1] = 1.
    assert sample(.2) == 1 / 3
    e.reset(.8, .8)
    assert sample(.25) == 0
