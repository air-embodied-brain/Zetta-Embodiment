#!/usr/bin/env python3
"""Clone a prepared native rollout and give its USD stage a grey environment."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--isaac-python', default='/home/user/miniconda3/envs/zetta-isaacsim/bin/python')
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    output = args.output.resolve()
    if not output.exists():
        shutil.copytree(source, output, copy_function=shutil.copy2)
    elif not (output/'episode_000000/scene.usd').is_file():
        raise FileExistsError(f'Output exists but is not a resumable scene copy: {output}')

    bundle = output/'episode_000000'
    stage_path = bundle/'scene.usd'
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'active_gpu': 0, 'physics_gpu': 0,
                         'multi_gpu': False, 'renderer': 'RayTracedLighting'})
    try:
        import omni.usd
        from pxr import Gf, UsdGeom, UsdLux, UsdShade, Sdf
        context = omni.usd.get_context()
        context.open_stage(str(stage_path))
        for _ in range(8):
            app.update()
        stage = context.get_stage()
        light_path = '/World/GreyBackground'
        light = UsdLux.DomeLight.Define(stage, light_path)
        light.CreateColorAttr(Gf.Vec3f(0.35, 0.35, 0.35))
        light.CreateIntensityAttr(1.0)
        # RTX does not display an untextured dome's color as a visible
        # background. Add a non-physical enclosing sphere with a grey
        # unlit material so every camera sees the requested background.
        backdrop_path = '/World/GreyBackgroundBackdrop'
        backdrop = UsdGeom.Sphere.Define(stage, backdrop_path)
        backdrop.CreateRadiusAttr(100.0)
        backdrop.CreateDoubleSidedAttr(True)
        material = UsdShade.Material.Define(stage, '/World/GreyBackgroundMaterial')
        shader = UsdShade.Shader.Define(stage, '/World/GreyBackgroundMaterial/Shader')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.35, 0.35, 0.35))
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(1.0)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        UsdShade.MaterialBindingAPI(backdrop.GetPrim()).Bind(material)
        stage.GetRootLayer().Save()
        execution_path = bundle/'pi05_execution.json'
        execution = json.loads(execution_path.read_text())
        execution['simulator_files_sha256']['scene.usd'] = sha256(stage_path)
        execution_path.write_text(json.dumps(execution, indent=2)+'\n')
        backend_path = bundle/'pi05_backend.json'
        backend = json.loads(backend_path.read_text())
        backend['execution_config_sha256'] = sha256(execution_path)
        backend_path.write_text(json.dumps(backend, indent=2)+'\n')

        trial_path = output/'trial.json'
        trial = json.loads(trial_path.read_text())
        trial['trial_id'] = trial.get('trial_id', 'native-rollout').removesuffix('-grey-background')+'-grey-background'
        trial['environment'].update({
            'scene': str(bundle),
            'mapping': str(bundle/'mapping.json'),
            'task': str(bundle/'task.yaml'),
            'model_contract': str(backend_path),
        })
        trial['gateway']['runtime_limits'] = str(output/'runtime_limits.json')
        trial_path.write_text(json.dumps(trial, indent=2)+'\n')

        entries = []
        for path in sorted(p for p in bundle.rglob('*') if p.is_file() and p.name != 'SHA256SUMS'):
            entries.append(f'{sha256(path)}  {path.relative_to(bundle).as_posix()}')
        (bundle/'SHA256SUMS').write_text('\n'.join(entries)+'\n')
        print(json.dumps({'status': 'created', 'trial': str(trial_path), 'bundle': str(bundle),
                          'stage': str(stage_path), 'background_rgb': [0.35, 0.35, 0.35],
                          'dome_light': '/World/GreyBackground'}, indent=2))
    finally:
        app.close()


if __name__ == '__main__':
    main()
