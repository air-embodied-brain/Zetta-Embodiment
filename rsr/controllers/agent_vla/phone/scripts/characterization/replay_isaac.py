"""Recover analysis poses by replaying committed actions; verify measured joints."""
import argparse
import json
import os
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rollout', type=Path)
    p.add_argument('--root', type=Path)
    p.add_argument('--target-body', default='laptop_display')
    a = p.parse_args()
    if a.root:
        import subprocess
        import sys
        from concurrent.futures import ThreadPoolExecutor
        rollouts = sorted(a.root.resolve().glob('variant_*/rollout*'))
        rollouts = [r for r in rollouts if (r/'result.json').is_file()]
        def worker(item):
            slot, items = item
            for root in items:
                output = root/'characterization'
                output.mkdir(exist_ok=True)
                if (output/'replay.json').is_file():
                    continue
                with (output/'replay.log').open('w') as log:
                    result = subprocess.run([sys.executable, '-m', 'scripts.characterization.replay_isaac',
                                             '--rollout', str(root), '--target-body', a.target_body],
                                            env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(slot),
                                                 'OMNI_KIT_ARGS': '--/renderer/multiGpu/enabled=false --/physics/cudaDevice=0'},
                                            stdout=log, stderr=subprocess.STDOUT)
                if result.returncode or not (output/'replay.json').is_file():
                    raise RuntimeError(f'Reconstruction failed: {root}; see {output}/replay.log')
                print(f'Completed {root.parent.name}', flush=True)
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(worker, [(i, rollouts[i::6]) for i in range(6)]))
        return
    if a.rollout is None:
        p.error('Specify --rollout or --root')
    os.environ['ARX_ISAAC_NO_CAMERAS'] = '1'
    from scripts.deployment.render_isaac_side_front import load_committed_steps
    from robots.arx.gateway.policy import load_policy_contract
    from robots.arx.pi05.execution import load_execution
    from robots.arx.isaacsim_environment import ArxIsaacSimEnv
    root = a.rollout.resolve()
    output = root / 'characterization'
    output.mkdir(exist_ok=True)
    cfg = json.loads((root/'private/trial.json').read_text())['environment']
    execution = load_execution(load_policy_contract(Path(cfg['model_contract'])))
    options = execution.environment_options(Path(cfg['scene']), Path(cfg['mapping']), Path(cfg['task']), 'isaacsim')
    env = ArxIsaacSimEnv(prepared_scene_bundle=cfg['scene'], mapping_path=cfg['mapping'],
                         task_manifest=cfg['task'], **options)
    try:
        from pxr import UsdGeom, UsdPhysics, Gf
        execution.configure_environment(env)
        env.reset(seed=cfg['seed'])
        def transform(path):
            prim = env._stage.GetPrimAtPath(path)
            if not prim.IsValid():
                raise ValueError(f'Missing prim: {path}')
            return UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.)
        joint = UsdPhysics.Joint.Get(env._stage, '/World/Joints/joint_lift')
        body = str(joint.GetBody1Rel().GetTargets()[0])
        local_anchor = joint.GetLocalPos1Attr().Get()
        def pose(index):
            target = transform('/World/Bodies/'+a.target_body)
            q = target.ExtractRotationQuat()
            return dict(frame_index=index, simulation_time_s=float(env.data.time),
                        target_position_m=list(target.ExtractTranslation()),
                        target_quaternion_wxyz=[q.GetReal(), *q.GetImaginary()],
                        finger_positions_m=[list(transform(path).ExtractTranslation()) for path in env.config['finger_prims']],
                        lift_joint_position_m=list(transform(body).Transform(Gf.Vec3d(*local_anchor))))
        frames = [pose(0)]
        steps, evaluations = load_committed_steps(root/'private/gateway/journal.sqlite3')
        maximum_error = 0.
        for index, target, measured in steps:
            env.step(target)
            if measured is None:
                raise ValueError(f'Missing measured state at {index}')
            maximum_error = max(maximum_error, float(np.max(np.abs(env._state()-measured))))
            frames.append(pose(index))
        if maximum_error >= 1e-4:
            raise ValueError(f'Replay differs from original measured state: {maximum_error}')
        success = evaluations[max(evaluations)]['evaluation']['evaluation']['success']
        report = dict(frames=len(frames), replay_max_state_abs_error=maximum_error,
                      success=success, source='native Isaac replay of committed journal actions',
                      target_body=a.target_body, joint_validation_tolerance=1e-4,
                      limitation='Original object poses were not logged; joint agreement validates replay but cannot independently verify original object motion.')
        (output/'poses.jsonl').write_text(''.join(json.dumps(frame)+'\n' for frame in frames))
        (output/'replay.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report), flush=True)
    finally:
        env.close()
        env.shutdown_runtime()


if __name__ == '__main__':
    main()
