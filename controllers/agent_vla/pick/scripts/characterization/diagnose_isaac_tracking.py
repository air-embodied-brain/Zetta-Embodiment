"""Controlled tracking probes on an isolated Isaac scene session (no VLA).

Hold bypasses policy filtering; step adds 0.05 rad to one joint after 1 s.
Replay uses the original raw targets, production filter, and interpolation.
All scene/drive changes are runtime-only. Run with the Isaac Python environment.
"""
import argparse
import dataclasses
import json
import os
from pathlib import Path
import sqlite3

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rollout', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=['hold', 'step', 'replay'], default='hold')
    parser.add_argument('--cases', nargs='+', choices=['baseline', 'zero_gravity', 'gain4'],
                        default=['baseline', 'zero_gravity', 'gain4'])
    parser.add_argument('--steps', type=int, default=120)
    parser.add_argument('--joint', type=int, default=8, help='14-channel index, excluding grippers')
    parser.add_argument('--step-rad', type=float, default=.05)
    parser.add_argument('--camera-mode', choices=['disabled', 'capture'], default='disabled')
    parser.add_argument('--no-filter', action='store_true', help='Replay ablation only')
    args = parser.parse_args()
    if args.steps < 1 or args.joint not in list(range(6)) + list(range(7, 13)):
        parser.error('positive steps and an arm joint index are required')
    if not np.isfinite(args.step_rad) or abs(args.step_rad) > .1 or args.step_rad == 0:
        parser.error('--step-rad must be nonzero, finite, and at most 0.1 rad in magnitude')
    if args.no_filter and args.mode != 'replay':
        parser.error('--no-filter is only meaningful with --mode replay')
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ['ARX_ISAAC_NO_CAMERAS'] = '1' if args.camera_mode == 'disabled' else '0'
    from robots.arx.gateway.policy import load_policy_contract
    from robots.arx.pi05.execution import load_execution
    from robots.arx.isaacsim_environment import ArxIsaacSimEnv
    cfg = json.loads((args.rollout/'private/trial.json').read_text())['environment']
    execution = load_execution(load_policy_contract(Path(cfg['model_contract'])))
    options = execution.environment_options(Path(cfg['scene']), Path(cfg['mapping']),
                                            Path(cfg['task']), 'isaacsim')
    env = ArxIsaacSimEnv(prepared_scene_bundle=cfg['scene'], mapping_path=cfg['mapping'],
                         task_manifest=cfg['task'], **options)
    summary = {'mode': args.mode, 'camera_mode': args.camera_mode,
               'step_joint': args.joint, 'step_rad': args.step_rad,
               'no_filter': args.no_filter, 'cases': {}}
    try:
        execution.configure_environment(env)
        if args.no_filter:
            env.task = dataclasses.replace(env.task, control=dataclasses.replace(
                env.task.control, arm_filter_alpha=1., gripper_filter_alpha=1.,
                max_joint_step=0., max_gripper_step=0.))
        if args.mode == 'replay':
            with sqlite3.connect(f'file:{args.rollout}/private/gateway/journal.sqlite3?mode=ro', uri=True) as db:
                targets = [json.loads(row[0])['target'] for row in db.execute(
                    "SELECT payload FROM records WHERE kind='step_intent' ORDER BY sequence")]
        for case in args.cases:
            env.reset(seed=cfg.get('seed', 0))
            controller = env._articulation.get_articulation_controller()
            kp, kd = [np.asarray(x).copy() for x in controller.get_gains()]
            if case == 'gain4':
                for channel in list(range(6)) + list(range(7, 13)):
                    kp[env._joint_indices[channel]] *= 4
                    kd[env._joint_indices[channel]] *= 2
                controller.set_gains(kps=kp, kds=kd)
            env._world.get_physics_context().set_gravity(0. if case == 'zero_gravity' else -9.81)
            joints = []
            for prim in env._stage.Traverse():
                if 'arm_joint' in prim.GetName():
                    joints.append({'path': str(prim.GetPath()), 'attributes': {
                        a.GetName(): str(a.Get()) for a in prim.GetAttributes()
                        if any(k in a.GetName().lower() for k in ('drive', 'force', 'velocity', 'friction'))}})
            (args.output/f'{case}_drives.json').write_text(json.dumps({
                'dof_names': env._articulation.dof_names, 'kp': kp.tolist(), 'kd': kd.tolist(),
                'max_efforts': np.asarray(controller.get_max_efforts()).tolist(),
                'authored_drives': joints}, indent=2)+'\n')
            hold = np.asarray(env.task.start_state).copy()
            records = []
            n = min(args.steps, len(targets)) if args.mode == 'replay' else args.steps
            for index in range(n):
                target = np.asarray(targets[index]) if args.mode == 'replay' else hold.copy()
                if args.mode == 'step' and index >= 20:
                    target[args.joint] += args.step_rad
                before = float(env._world.current_time)
                if args.mode == 'replay':
                    _, _, terminated, truncated, info = env.step(target)
                    command = np.asarray(info['processed_action'])
                else:
                    command = target
                    for _ in range(env.config['commands_per_action']):
                        env._apply_command(command)
                    if args.camera_mode == 'capture':
                        env._capture_cameras()
                state = env._state()
                geometry = env.physics_diagnostics()
                q = command[7:13]
                p, r, _ = execution.adapter.arms[1].fk(q)
                measured_p, measured_r, _ = execution.adapter.arms[1].fk(state[7:13])
                angle = float(np.degrees(np.arccos(np.clip((np.trace(r.T@measured_r)-1)/2, -1, 1))))
                record = dict(step=index+1, actual=state.tolist(), command=command.tolist(),
                    joint_error_rad=(state-command).tolist(),
                    right_wrist_position_error_m=float(np.linalg.norm(p-measured_p)),
                    right_wrist_orientation_error_deg=angle,
                    world_elapsed_s=float(env._world.current_time)-before,
                    declared_step_s=env.config['commands_per_action']*env.config['physics_steps_per_command']*env.config['physics_dt'],
                    geometry=geometry)
                records.append(record)
                if (index+1) % 30 == 0:
                    print(case, index+1, 'position error m', record['right_wrist_position_error_m'], flush=True)
                if args.mode == 'replay' and (terminated or truncated):
                    break
            tail = records[-min(20, len(records)):]
            report = dict(steps=len(records),
                tail_mean_joint_error_rad=np.mean([r['joint_error_rad'] for r in tail], axis=0).tolist(),
                mean_right_wrist_position_error_m=float(np.mean([r['right_wrist_position_error_m'] for r in records])),
                tail_mean_right_wrist_position_error_m=float(np.mean([r['right_wrist_position_error_m'] for r in tail])),
                tail_mean_right_wrist_orientation_error_deg=float(np.mean([r['right_wrist_orientation_error_deg'] for r in tail])),
                max_time_accounting_error_s=max(abs(r['world_elapsed_s']-r['declared_step_s']) for r in records))
            (args.output/f'{case}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
            summary['cases'][case] = report
            (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
            print(json.dumps({case: report}), flush=True)
    finally:
        env.close()
        env.shutdown_runtime()


if __name__ == '__main__':
    main()
