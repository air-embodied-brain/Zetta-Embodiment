"""Task-independent LIFT robot physics, authored into USD at conversion time."""
from copy import deepcopy

ROBOT_PHYSICS_DEFAULTS = {
    'schema_version': 'arx.lift.physics.v1',
    'angular_drive': {'stiffness_per_degree': 3000.0, 'damping_per_degree_s': 70.0, 'passive_damping': 0.2, 'max_effort_Nm': 100.0},
    'finger_drive': {'stiffness_N_m': 4000.0, 'damping_N_s_m': 6.0, 'passive_damping': 1.0, 'max_effort_N': 4.0},
    'gravity_compensation': True,
    'lift_drive': {'stiffness_N_m': 800.0, 'damping_N_s_m': 70.0, 'max_effort_N': 2000.0,
                   'support_effort_N': 436.15590230083495, 'lifted_mass_kg': 44.46033751964569},
    'rigid_body': {'linear_damping': 0.15, 'angular_damping': 0.15, 'max_depenetration_velocity_m_s': 3.0,
                   'solver_position_iterations': 16, 'solver_velocity_iterations': 4},
    'articulation': {'self_collision': False, 'solver_position_iterations': 16, 'solver_velocity_iterations': 4},
    'contact': {'offset_m': 0.001, 'rest_offset_m': 0.0},
    'robot_material': {'static_friction': 0.7, 'dynamic_friction': 0.7, 'restitution': 0.0},
}

_PREVIOUS_ROBOT_PHYSICS_DEFAULTS = {
    'schema_version': 'arx.lift.physics.v1',
    'angular_drive': {'stiffness_per_degree': 800.0, 'damping_per_degree_s': 70.0, 'max_effort_Nm': 2000.0},
    'finger_drive': {'stiffness_N_m': 2500.0, 'damping_N_s_m': 70.0, 'max_effort_N': 2000.0},
    'lift_drive': {'stiffness_N_m': 800.0, 'damping_N_s_m': 70.0, 'max_effort_N': 2000.0,
                   'support_effort_N': 436.15590230083495, 'lifted_mass_kg': 44.46033751964569},
    'rigid_body': {'linear_damping': 0.15, 'angular_damping': 0.15, 'max_depenetration_velocity_m_s': 3.0,
                   'solver_position_iterations': 16, 'solver_velocity_iterations': 4},
    'articulation': {'self_collision': False, 'solver_position_iterations': 16, 'solver_velocity_iterations': 4},
    'contact': {'offset_m': 0.001, 'rest_offset_m': 0.0},
    'robot_material': {'static_friction': 0.7, 'dynamic_friction': 0.7, 'restitution': 0.0},
}


def calibration_robot_physics(calibration):
    value = calibration.get('robot', {}).get('isaacsim_physics', ROBOT_PHYSICS_DEFAULTS)
    # Portable archives can carry the previous shared defaults. New bundles
    # take the current contract; unrelated or task-specific overrides fail.
    if value == _PREVIOUS_ROBOT_PHYSICS_DEFAULTS:
        value = ROBOT_PHYSICS_DEFAULTS
    # The multitask rollout package uses the same contract with a 20 N finger cap.
    higher_force = deepcopy(ROBOT_PHYSICS_DEFAULTS)
    higher_force['finger_drive']['max_effort_N'] = 20.0
    if value not in (ROBOT_PHYSICS_DEFAULTS, higher_force):
        raise ValueError('unsupported LIFT physics contract; expected arx.lift.physics.v1 defaults or 20 N finger effort')
    return deepcopy(value)


def apply_robot_physics(stage, cfg, joint_root):
    """Author absolute values; retain task geometry, fluid parameters and reset pose."""
    from pxr import Gf, Usd, UsdPhysics, UsdShade, PhysxSchema
    spec = cfg['robot_physics']
    calibration_robot_physics({'robot': {'isaacsim_physics': spec}})
    joint_paths = {str(joint_root).rstrip('/') + '/' + name for channel in cfg['joint_names']
                   for name in (channel if isinstance(channel, list) else [channel])}
    joint_paths.update(str(joint_root).rstrip('/') + '/' + n for n in ('joint_lift', 'joint_h_1', 'joint_h_2', 'joint_wheel1', 'joint_wheel2', 'joint_wheel3'))
    # Joint body targets identify the robot without also selecting task bodies
    # under the same /PlacedRobot/Bodies namespace.
    bodies = set()
    for path in joint_paths:
        prim = stage.GetPrimAtPath(path)
        if not prim: continue
        joint = UsdPhysics.Joint(prim)
        bodies.update(str(t) for rel in (joint.GetBody0Rel(), joint.GetBody1Rel()) for t in rel.GetTargets())
    if cfg['articulation_prim'] not in bodies:
        raise ValueError('robot physics contract cannot resolve articulation body')
    lift_path = str(joint_root).rstrip('/') + '/joint_lift'
    channels = cfg['joint_names']
    arm_paths = {str(joint_root).rstrip('/') + '/' + name
                 for channel in (*channels[:6], *channels[7:13])
                 for name in (channel if isinstance(channel, list) else [channel])}
    finger_paths = {str(joint_root).rstrip('/') + '/' + name
                    for index in (6, 13) for name in channels[index]}
    lift = stage.GetPrimAtPath(lift_path)
    positions = cfg['initial_joint_positions']
    fixed = cfg.get('fixed_joint_positions', {})
    q = positions.get('joint_lift', fixed.get('joint_lift'))
    if lift and lift.IsA(UsdPhysics.FixedJoint):
        if q is None: raise ValueError('cannot restore driven lift without its initial height')
        # Existing weld uses J0 * translation(Z, q). Undo only that motion.
        joint = UsdPhysics.Joint(lift)
        rot = joint.GetLocalRot0Attr().Get()
        pos = Gf.Vec3d(joint.GetLocalPos0Attr().Get()) - Gf.Rotation(Gf.Quatd(rot)).TransformDir(Gf.Vec3d(0, 0, float(q)))
        lift.SetTypeName('PhysicsPrismaticJoint')
        joint.GetLocalPos0Attr().Set(Gf.Vec3f(pos))
        prismatic = UsdPhysics.PrismaticJoint(lift)
        prismatic.CreateAxisAttr('Z'); prismatic.CreateLowerLimitAttr(0.0); prismatic.CreateUpperLimitAttr(0.86)
    if lift:
        if q is None: raise ValueError('driven lift requires an initial height')
        positions['joint_lift'] = float(q)
        fixed.pop('joint_lift', None)
        cfg['auxiliary_joint_hold'] = {'joint_lift': {
            'mode': 'position_drive_plus_constant_effort', 'position_m': float(q),
            'effort_N': spec['lift_drive']['support_effort_N'], 'lifted_mass_kg': spec['lift_drive']['lifted_mass_kg']}}
    for path in sorted(joint_paths):
        prim = stage.GetPrimAtPath(path)
        if not prim: continue
        if path in arm_paths:
            d = spec['angular_drive']; axis = 'angular'
            kp, kd, passive, effort = (d['stiffness_per_degree'], d['damping_per_degree_s'],
                                       d['passive_damping'], d['max_effort_Nm'])
        elif path in finger_paths:
            d = spec['finger_drive']; axis = 'linear'
            kp, kd, passive, effort = (d['stiffness_N_m'], d['damping_N_s_m'],
                                       d['passive_damping'], d['max_effort_N'])
        elif path == lift_path and prim.IsA(UsdPhysics.PrismaticJoint):
            d = spec['lift_drive'] if path == lift_path else spec['finger_drive']; axis = 'linear'
            kp, kd, effort = d['stiffness_N_m'], d['damping_N_s_m'], d['max_effort_N']
            passive = 0.0
        else: continue
        drive = UsdPhysics.DriveAPI.Apply(prim, axis)
        # USD has one drive damping term per joint axis. With zero target
        # velocity, actuator kv and passive viscous damping add linearly.
        drive.CreateTypeAttr('force'); drive.CreateStiffnessAttr(kp)
        drive.CreateDampingAttr(kd + passive); drive.CreateMaxForceAttr(effort)
        if path == lift_path: drive.CreateTargetPositionAttr(float(q)); drive.CreateTargetVelocityAttr(0.0)
    for path in sorted(bodies):
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI): continue
        rb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim); d = spec['rigid_body']
        rb.CreateLinearDampingAttr(d['linear_damping']); rb.CreateAngularDampingAttr(d['angular_damping'])
        rb.CreateMaxDepenetrationVelocityAttr(d['max_depenetration_velocity_m_s'])
        rb.CreateSolverPositionIterationCountAttr(d['solver_position_iterations']); rb.CreateSolverVelocityIterationCountAttr(d['solver_velocity_iterations'])
        rb.CreateDisableGravityAttr(bool(spec['gravity_compensation']))
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            art = PhysxSchema.PhysxArticulationAPI.Apply(prim); d = spec['articulation']
            art.CreateEnabledSelfCollisionsAttr(d['self_collision'])
            art.CreateSolverPositionIterationCountAttr(d['solver_position_iterations']); art.CreateSolverVelocityIterationCountAttr(d['solver_velocity_iterations'])
    # Bind the same contact material to robot colliders, independently of task materials.
    material_path = str(cfg['articulation_prim']).rsplit('/Bodies/', 1)[0] + '/Materials/SharedRobotPhysics'
    material = UsdShade.Material.Define(stage, material_path)
    mat = UsdPhysics.MaterialAPI.Apply(material.GetPrim()); d = spec['robot_material']
    mat.CreateStaticFrictionAttr(d['static_friction']); mat.CreateDynamicFrictionAttr(d['dynamic_friction']); mat.CreateRestitutionAttr(d['restitution'])
    # Contact margin is constant for ALL scene colliders, including task/support.
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            api.CreateContactOffsetAttr(spec['contact']['offset_m']); api.CreateRestOffsetAttr(spec['contact']['rest_offset_m'])
            if any(str(prim.GetPath()) == b or str(prim.GetPath()).startswith(b + '/') for b in bodies):
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose='physics')
    return {'robot_bodies': len(bodies), 'robot_joints': len(joint_paths), 'contract': spec['schema_version']}
