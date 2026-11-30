#!/usr/bin/env python3
"""GPU integration check for a converted scene, including population loss reset."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from robots.arx.isaacsim_environment import ArxIsaacSimEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    root = args.bundle.resolve(strict=True)
    env = ArxIsaacSimEnv(prepared_scene_bundle=str(root),
                         mapping_path=str(root / 'mapping.json'),
                         task_manifest=str(root / 'task.yaml'))
    from pxr import UsdGeom
    import carb
    import omni.kit.app
    report = dict(status='passed', physics_steps_per_cycle=20, cycles=[],
                  isaac_sim_version='5.1.0', gpu=carb.settings.get_settings().get('/renderer/activeGpu'),
                  extensions=omni.kit.app.get_app().get_extension_manager().get_enabled_extension_id('omni.physx'),
                  task_success='unscored', leakage_and_transfer='not evaluated')
    try:
        for cycle in range(2):
            env._reset_native(0)
            population = []
            for entry, positions, velocities in env._particle_resets:
                prim = env._stage.GetPrimAtPath(entry['particles_prim'])
                particles = UsdGeom.PointInstancer(prim) if prim.IsA(UsdGeom.PointInstancer) else UsdGeom.Points(prim)
                attr = particles.GetPositionsAttr() if prim.IsA(UsdGeom.PointInstancer) else particles.GetPointsAttr()
                np.testing.assert_allclose(np.asarray(attr.Get()), positions, rtol=0, atol=1e-7)
                np.testing.assert_allclose(np.asarray(particles.GetVelocitiesAttr().Get()), velocities, rtol=0, atol=1e-7)
                population.append((particles, attr, positions))
            for _ in range(20):
                env._world.step(render=False)
            images = env._capture_cameras()
            counts = []
            for particles, attr, initial in population:
                current = np.asarray(attr.Get())
                assert current.shape == initial.shape and np.isfinite(current).all()
                assert np.isfinite(np.asarray(particles.GetVelocitiesAttr().Get())).all()
                counts.append(dict(count=len(current), max_displacement_m=float(np.linalg.norm(current-initial, axis=1).max())))
                # Simulate lost particles. Next reset must recreate their full
                # population and original ordering from a fresh physics scene.
                attr.Set(attr.Get()[:1])
                particles.GetVelocitiesAttr().Set(particles.GetVelocitiesAttr().Get()[:1])
                if isinstance(particles, UsdGeom.PointInstancer):
                    particles.GetProtoIndicesAttr().Set(particles.GetProtoIndicesAttr().Get()[:1])
            report['cycles'].append(dict(particles=counts, cameras={k: list(v.shape) for k, v in images.items()}))
        args.report.write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report), flush=True)
    finally:
        env.shutdown_runtime()


if __name__ == '__main__':
    main()
