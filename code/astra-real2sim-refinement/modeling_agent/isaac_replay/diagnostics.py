"""Deterministic, isolated controller and joint-coordinate experiments."""
import json
import xml.etree.ElementTree as ET
import numpy as np


def fk(urdf, values, root_world):
    from scipy.spatial.transform import Rotation
    tree = ET.parse(urdf).getroot()
    pending = tree.findall('joint')
    children = {j.find('child').get('link') for j in pending}
    root = next(l.get('name') for l in tree.findall('link') if l.get('name') not in children)
    poses = {root: root_world}
    while pending:
        count = len(pending)
        for j in pending[:]:
            parent, child = [j.find(k).get('link') for k in ('parent', 'child')]
            if parent not in poses:
                continue
            o = j.find('origin'); t = np.eye(4); motion = np.eye(4)
            if o is not None:
                t[:3, 3] = np.fromstring(o.get('xyz', '0 0 0'), sep=' ')
                t[:3, :3] = Rotation.from_euler('xyz', np.fromstring(o.get('rpy', '0 0 0'), sep=' ')).as_matrix()
            if j.get('type') != 'fixed':
                a = np.fromstring(j.find('axis').get('xyz'), sep=' '); a /= np.linalg.norm(a)
                if j.get('type') == 'prismatic':
                    motion[:3, 3] = a*values[j.get('name')]
                else:
                    motion[:3, :3] = Rotation.from_rotvec(a*values[j.get('name')]).as_matrix()
            poses[child] = poses[parent]@t@motion
            pending.remove(j)
        if len(pending) == count:
            raise ValueError('Disconnected URDF')
    return poses


def run_diagnostics(stage, world, robot, urdf, native_body, names, q0, dt, out, args, reference, fixed=None):
    from pxr import UsdGeom
    from scipy.spatial.transform import Rotation
    from isaacsim.core.utils.types import ArticulationAction
    import omni.physx
    from pxr import PhysicsSchemaTools
    contact_rows = []
    current_case = ['initial', 0]
    def on_contact(headers, data):
        for h in headers:
            pair = [str(PhysicsSchemaTools.intToSdfPath(x)) for x in (h.actor0,h.actor1)]
            samples = data[h.contact_data_offset:h.contact_data_offset+h.num_contact_data]
            if samples:
                contact_rows.append({'case': current_case[0], 'step': current_case[1], 'pair': pair,
                                     'penetration_m': max(0., max(-float(c.separation) for c in samples)),
                                     'impulse_ns': max(float(np.linalg.norm(c.impulse)) for c in samples)})
    subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(on_contact)
    links = [l.get('name') for l in ET.parse(urdf).getroot().findall('link')]
    joints = {j.get('name'): j for j in ET.parse(urdf).getroot().findall('joint')}
    def poses():
        cache = UsdGeom.XformCache()
        return {n: np.array(cache.GetLocalToWorldTransform(native_body(n))).T for n in links}
    root_world = poses()['base_link'].copy()
    rows = []; traces = []
    def compare():
        q = robot.get_joint_positions().copy()
        expected = fk(urdf, {**(fixed or {}), **dict(zip(names, q))}, root_world)
        actual = poses()
        errors = {}
        for n in links:
            d = np.linalg.inv(expected[n])@actual[n]
            errors[n] = {'position_m': float(np.linalg.norm(d[:3, 3])),
                         'angle_rad': float(np.linalg.norm(Rotation.from_matrix(d[:3, :3]).as_rotvec()))}
        return {'max_position_m': max(x['position_m'] for x in errors.values()),
                'max_angle_rad': max(x['angle_rad'] for x in errors.values()), 'links': errors}
    initial = compare()
    cases = [('hold', None)]
    if not args.diagnostic_hold_only:
        cases += [(n, i) for i, n in enumerate(names) if n not in ('joint_wheel1','joint_wheel2','joint_wheel3')]
        cases += [('recorded_trajectory', None)]
    for label, index in cases:
        robot.set_joint_positions(q0.copy()); robot.set_joint_velocities(np.zeros_like(q0))
        robot.apply_action(ArticulationAction(joint_positions=q0.copy()))
        world.physics_sim_view.update_articulations_kinematic()
        target = q0.copy(); delta = 0.
        if index is not None:
            j = joints[names[index]]
            delta = .005 if j.get('type') == 'prismatic' else .05
            limit = j.find('limit')
            if j.get('type') != 'continuous' and limit is not None and target[index]+delta > float(limit.get('upper')):
                delta = -delta
            target[index] += delta
        peak = np.zeros_like(q0); vmax = 0.; first = None
        duration = 2. if label == 'recorded_trajectory' else .5
        for step in range(round(duration/dt)):
            current_case[:] = [label, step]
            if label == 'recorded_trajectory':
                values = reference.at(step*dt)
                target = np.array([values.get(n, q0[i]) for i, n in enumerate(names)])
            robot.apply_action(ArticulationAction(joint_positions=target))
            world.step(render=False)
            q = robot.get_joint_positions().copy(); v = robot.get_joint_velocities().copy()
            peak = np.maximum(peak, abs(q-target)); vmax = max(vmax, float(abs(v).max()))
            if step == 0: first = q.tolist()
            traces.append((label, (step+1)*dt, q, v, target.copy()))
        movement = q-q0
        off = movement.copy()
        if index is not None: off[index] = 0
        rows.append({'case': label, 'command_delta': delta, 'actual_delta': None if index is None else float(movement[index]),
                     'largest_motion_joint': names[int(abs(movement).argmax())],
                     'maximum_other_joint_motion': float(abs(off).max()),
                     'maximum_tracking_error': float(peak.max()), 'maximum_velocity': vmax,
                     'first_step_qpos': first, 'final_qpos': q.tolist(), 'fk': compare()})
        print('JOINT_DIAGNOSTIC '+json.dumps({k:v for k,v in rows[-1].items() if k not in ('fk','first_step_qpos','final_qpos')}), flush=True)
    result = {'contacts': args.diagnostic_contacts, 'gravity_enabled': args.diagnostic_gravity, 'duration_per_case_s': .5,
              'joint_names': names, 'fixed_joint_positions': fixed or {},
              'initial_qpos': q0.tolist(), 'initial_fk': initial, 'cases': rows}
    angular = np.array([joints[n].get('type') != 'prismatic' for n in names])
    for row in rows:
        trace = [t for t in traces if t[0] == row['case']]
        error = np.abs(np.array([t[2]-t[4] for t in trace]))
        row['angular_max_rad'] = float(error[:, angular].max())
        row['linear_max_m'] = float(error[:, ~angular].max())
        row['duration_s'] = trace[-1][1]
    isolated = args.diagnostic_contacts == 'none' and not args.diagnostic_gravity
    checks = {
        'initial_fk_matches_urdf': initial['max_position_m'] < 1e-5 and initial['max_angle_rad'] < 1e-4,
        'hold_stable': rows[0]['angular_max_rad'] < 1e-4 and rows[0]['linear_max_m'] < 1e-5,
        'all_final_link_poses_match_urdf': all(r['fk']['max_position_m'] < 1e-5 and r['fk']['max_angle_rad'] < 1e-4 for r in rows),
    }
    if isolated and not args.diagnostic_hold_only:
        pulses = [r for r in rows if r['command_delta']]
        checks['pulse_sign_and_scale'] = all(abs(r['actual_delta']/r['command_delta']-1) < .15 for r in pulses)
        checks['pulse_moves_named_joint'] = all(r['largest_motion_joint'] == r['case'] for r in pulses)
        checks['recorded_tracking'] = rows[-1]['angular_max_rad'] < .3 and rows[-1]['linear_max_m'] < .03
    result['checks'] = checks
    result['checks_passed'] = all(checks.values())
    result['scope'] = 'Diagnostic isolation only; never complete physical replay acceptance'
    result['disabled_collision_subtrees'] = args.diagnostic_disable_prim
    result['contact_events'] = contact_rows
    subscription = None
    (out/'joint_diagnostics.json').write_text(json.dumps(result, indent=2)+'\n')
    np.savez_compressed(out/'joint_diagnostics.npz', case=np.array([r[0] for r in traces]),
                        time_s=np.array([r[1] for r in traces]), qpos=np.array([r[2] for r in traces]),
                        qvel=np.array([r[3] for r in traces]), targets=np.array([r[4] for r in traces]), joint_names=names)
    return result
