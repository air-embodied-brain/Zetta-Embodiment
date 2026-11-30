#!/usr/bin/env python3
"""Clone a converted scene and apply declared rigid world-frame pose deltas."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

AXES = ('x', 'y', 'z')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def validate_interface(spec):
    if spec.get('schema_version') != 'arx.scene_parameterization.v1':
        raise ValueError('unsupported parameterization schema')
    required = {'schema_version', 'objects', 'task_relevant_objects'}
    if not required.issubset(spec) or set(spec) - required - {'particle_attachments'}:
        raise ValueError('parameterization requires objects and task_relevant_objects only')
    objects = spec['objects']
    if not isinstance(objects, dict) or not objects:
        raise ValueError('objects must be a nonempty mapping')
    owned = set()
    for name, obj in objects.items():
        if not isinstance(name, str) or not name or not isinstance(obj, dict):
            raise ValueError('object IDs must be nonempty strings and entries must be objects')
        if set(obj) != {'prim_paths', 'translate_axes', 'rotate_axes', 'attached_objects'}:
            raise ValueError(f'{name}: unexpected or missing object fields')
        if not isinstance(obj['prim_paths'], list) or not obj['prim_paths']:
            raise ValueError(f'{name}: prim_paths must include the primary prim first')
        for path in obj['prim_paths']:
            if not isinstance(path, str) or not path.startswith('/') or path == '/':
                raise ValueError(f'{name}: invalid prim path {path}')
            if path in owned:
                raise ValueError(f'prim has multiple owners: {path}')
            owned.add(path)
        for key in ('translate_axes', 'rotate_axes'):
            if not isinstance(obj[key], list) or len(set(obj[key])) != len(obj[key]) or set(obj[key]) - set(AXES):
                raise ValueError(f'{name}: invalid {key}')
    parents = {}
    for name, obj in objects.items():
        if not isinstance(obj['attached_objects'], list):
            raise ValueError(f'{name}: attached_objects must be a list')
        for child in obj['attached_objects']:
            if child not in objects or child in parents:
                raise ValueError(f'{name}: unknown or multiply attached object {child}')
            parents[child] = name
    for name in objects:
        seen = set()
        node = name
        while node in parents:
            if node in seen:
                raise ValueError('attachment cycle')
            seen.add(node)
            node = parents[node]
    if not isinstance(spec['task_relevant_objects'], list) or set(spec['task_relevant_objects']) - objects.keys():
        raise ValueError('unknown task-relevant object')
    attachments = spec.get('particle_attachments', [])
    if not isinstance(attachments, list):
        raise ValueError('particle_attachments must be a list')
    attached_prims = set()
    for attachment in attachments:
        if (not isinstance(attachment, dict)
                or set(attachment) != {'object', 'particles_prim', 'reset_file'}):
            raise ValueError('particle attachment requires object, particles_prim and reset_file')
        if (not isinstance(attachment['object'], str) or not attachment['object']
                or attachment['object'] not in objects):
            raise ValueError(f"particle attachment references unknown object: {attachment['object']}")
        prim = attachment['particles_prim']
        if not isinstance(prim, str) or not prim.startswith('/') or prim == '/':
            raise ValueError(f'invalid particle prim path: {prim}')
        if prim in attached_prims:
            raise ValueError(f'duplicate particle attachment: {prim}')
        attached_prims.add(prim)
        reset_file = attachment['reset_file']
        if (not isinstance(reset_file, str) or not reset_file
                or Path(reset_file).is_absolute() or '..' in Path(reset_file).parts):
            raise ValueError(f'invalid particle reset file: {reset_file}')
    # A USD child must have the same declared owner as its ancestor: hierarchy
    # already propagates motion. Cross-group hierarchy would apply it twice.
    for path in owned:
        if any(path.startswith(other + '/') for other in owned if other != path):
            raise ValueError('prim_paths must be disjoint USD subtrees; omit nested descendants')
    return parents


def validate_changes(spec, changes):
    validate_interface(spec)
    if not isinstance(changes, dict) or set(changes) - spec['objects'].keys():
        raise ValueError('changes must reference declared objects')
    for name, change in changes.items():
        if not isinstance(change, dict) or set(change) - {'translation_m', 'rotation_deg'}:
            raise ValueError(f'{name}: unknown change fields')
        for field, permission in [('translation_m', 'translate_axes'), ('rotation_deg', 'rotate_axes')]:
            values = change.get(field, [0, 0, 0])
            if not isinstance(values, list) or len(values) != 3 or any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
                raise ValueError(f'{name}.{field}: expected three finite numbers')
            if any(v != 0 and axis not in spec['objects'][name][permission] for axis, v in zip(AXES, values)):
                raise ValueError(f'{name}: forbidden {field} axis')


def reseal(root):
    bundle = root / 'episode_000000'
    execution = read(bundle / 'pi05_execution.json')
    for key, name in [('task_sha256', 'task.yaml'), ('scene_xml_sha256', 'scene.xml'), ('mapping_sha256', 'mapping.json')]:
        execution[key] = digest(bundle / name)
    for name in execution['simulator_files_sha256']:
        execution['simulator_files_sha256'][name] = digest(bundle / name)
    write(bundle / 'pi05_execution.json', execution)
    backend = read(bundle / 'pi05_backend.json')
    backend['execution_config_sha256'] = digest(bundle / backend['execution_config'])
    write(bundle / 'pi05_backend.json', backend)
    files = sorted(p for p in bundle.rglob('*') if p.is_file() and p.name != 'SHA256SUMS')
    (bundle / 'SHA256SUMS').write_text(''.join(f'{digest(p)}  {p.relative_to(bundle).as_posix()}\n' for p in files))
    lock = {'schema_version': 'arx.native.parameterization_lock.v1', 'files': {
        p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob('*'))
        if p.is_file() and p.name not in {'execution.lock.json', 'READY.json', 'PARAMETERIZED.json'}}}
    write(root / 'execution.lock.json', lock)


def validate_parameterized(root, base=None, changes=None):
    """Return whether an existing candidate is intact enough to resume staging."""
    root = Path(root).resolve()
    marker_path = root / 'PARAMETERIZED.json'
    if not marker_path.is_file():
        marker_path = root / 'READY.json'  # accept candidates created by older versions
    lock_path = root / 'execution.lock.json'
    applied_path = root / 'parameterization_applied.json'
    if not marker_path.is_file() or not lock_path.is_file() or not applied_path.is_file():
        return False
    try:
        marker = read(marker_path)
        lock = read(lock_path)
        applied = read(applied_path)
        if marker.get('execution_lock_sha256') != digest(lock_path):
            return False
        if lock.get('schema_version') != 'arx.native.parameterization_lock.v1':
            return False
        for relative, expected in lock.get('files', {}).items():
            path = (root / relative).resolve(strict=True)
            if not path.is_relative_to(root) or not path.is_file() or digest(path) != expected:
                return False
        if base is not None and applied.get('base') != str(Path(base).resolve()):
            return False
        if changes is not None and applied.get('changes') != changes:
            return False
        bundle = root / 'episode_000000'
        return all((bundle / name).is_file() for name in
                   ('scene.usd', 'task.yaml', 'isaacsim.json', 'SHA256SUMS'))
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


def edit_stage(bundle, spec, changes):
    parents = validate_interface(spec)
    if not changes or all(
        all(float(value) == 0 for value in change.get(field, [0, 0, 0]))
        for change in changes.values()
        for field in ("translation_m", "rotation_deg")
    ):
        return
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    cfg = read(bundle / 'isaacsim.json')
    stage_path = bundle / cfg['stage']
    stage = Usd.Stage.Open(str(stage_path))
    if not stage or stage.GetRootLayer().subLayerPaths:
        raise ValueError('parameterization requires a self-contained stage without sublayers')
    cache = UsdGeom.XformCache()
    objects = spec['objects']
    world = {}
    for obj in objects.values():
        for path in obj['prim_paths']:
            prim = stage.GetPrimAtPath(path)
            if not prim or not UsdGeom.Xformable(prim):
                raise ValueError(f'missing/nontransformable prim: {path}')
            if prim.HasAuthoredReferences() or prim.HasPayload() or prim.IsInstance():
                raise ValueError(f'external/instanced movable prim unsupported: {path}')
            xf = UsdGeom.Xformable(prim)
            if any(op.GetNumTimeSamples() for op in xf.GetOrderedXformOps()):
                raise ValueError(f'animated transform unsupported: {path}')
            world[path] = cache.GetLocalToWorldTransform(prim)
    # Identify the whole robot through joint body connectivity, including
    # sibling links. The robot cannot be a parameterization target.
    protected = {cfg['articulation_prim'], *cfg['camera_prims'].values(), *cfg['finger_prims']}
    joints = [UsdPhysics.Joint(p) for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)]
    while True:
        previous = set(protected)
        for joint in joints:
            bodies = {str(p) for p in (*joint.GetBody0Rel().GetTargets(), *joint.GetBody1Rel().GetTargets())}
            if bodies & protected:
                protected |= bodies
        if protected == previous:
            break
    if any(p == r or p.startswith(r + '/') or r.startswith(p + '/') for p in world for r in protected):
        raise ValueError('parameterization overlaps protected robot/camera prims')
    deltas = {}
    def delta(name):
        if name in deltas:
            return deltas[name]
        change = changes.get(name, {})
        pivot = world[objects[name]['prim_paths'][0]].ExtractTranslation()
        shift = Gf.Matrix4d().SetTranslate(Gf.Vec3d(*change.get('translation_m', [0, 0, 0])))
        rotation = Gf.Matrix4d(1)
        for axis, angle in zip(AXES, change.get('rotation_deg', [0, 0, 0])):
            vector = Gf.Vec3d(*(1 if a == axis else 0 for a in AXES))
            rotation = rotation * Gf.Matrix4d().SetRotate(Gf.Rotation(vector, angle))
        value = Gf.Matrix4d().SetTranslate(-pivot) * rotation * Gf.Matrix4d().SetTranslate(pivot) * shift
        if name in parents:
            value = value * delta(parents[name])
        deltas[name] = value
        return value
    by_path = {p: delta(name) for name, obj in objects.items() for p in obj['prim_paths']}
    # A joint to an unmoved/world body cannot retain its frames under a move.
    def motion(path):
        return next((d for p, d in by_path.items() if path == p or path.startswith(p + '/')), Gf.Matrix4d(1))
    import numpy as np

    def transform_vectors(values, transform, *, directions=False):
        apply = transform.TransformDir if directions else transform.Transform
        return np.asarray([
            tuple(apply(Gf.Vec3d(*(float(component) for component in value))))
            for value in values
        ], dtype=np.float32)

    from pxr import Vt
    fluids = {entry['particles_prim']: entry['reset_file']
              for entry in cfg.get('particle_fluids', [])}
    for attachment in spec.get('particle_attachments', []):
        if fluids.get(attachment['particles_prim']) != attachment['reset_file']:
            raise ValueError(f"particle attachment does not match scene manifest: {attachment['particles_prim']}")
        attached_delta = delta(attachment['object'])
        if Gf.IsClose(attached_delta, Gf.Matrix4d(1), 1e-12):
            continue
        particle_prim = stage.GetPrimAtPath(attachment['particles_prim'])
        if not particle_prim or not particle_prim.IsValid():
            raise ValueError(f"missing particle prim: {attachment['particles_prim']}")
        if particle_prim.IsA(UsdGeom.PointInstancer):
            positions_attr = UsdGeom.PointInstancer(particle_prim).GetPositionsAttr()
        elif particle_prim.IsA(UsdGeom.Points):
            positions_attr = UsdGeom.Points(particle_prim).GetPointsAttr()
        else:
            raise ValueError(f"unsupported particle prim: {attachment['particles_prim']}")
        particle_world = cache.GetLocalToWorldTransform(particle_prim)
        local_delta = particle_world * attached_delta * particle_world.GetInverse()
        rotation_delta = Gf.Matrix4d(local_delta)
        rotation_delta.SetTranslateOnly(Gf.Vec3d(0))
        reset_path = bundle / attachment['reset_file']
        with np.load(reset_path, allow_pickle=False) as reset:
            state = {name: reset[name].copy() for name in reset.files}
        state['positions'] = transform_vectors(state['positions'], local_delta)
        state['velocities'] = transform_vectors(state['velocities'], rotation_delta,
                                                directions=True)
        np.savez(reset_path, **state)
        authored_positions = transform_vectors(np.asarray(positions_attr.Get()), local_delta)
        positions_attr.Set(Vt.Vec3fArray.FromNumpy(authored_positions))
    for joint in joints:
        sides = [joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()]
        if any(len(s) > 1 for s in sides):
            raise ValueError('unsupported multi-body joint')
        motions = [motion(str(s[0])) if s else Gf.Matrix4d(1) for s in sides]
        if not Gf.IsClose(motions[0], motions[1], 1e-10):
            raise ValueError(f'movement breaks joint attachment: {joint.GetPath()}')
    for path, d in by_path.items():
        if Gf.IsClose(d, Gf.Matrix4d(1), 1e-12):
            continue
        prim = stage.GetPrimAtPath(path)
        local = world[path] * d * cache.GetParentToWorldTransform(prim).GetInverse()
        # Retain all existing transform attributes; change only the op order and
        # one dedicated matrix op. Other authored properties are untouched.
        xf = UsdGeom.Xformable(prim)
        reset = xf.GetResetXformStack()
        if reset:
            local = world[path] * d
        op = next((op for op in xf.GetOrderedXformOps() if op.GetOpName() == 'xformOp:transform:parameterization'), None)
        if op is None:
            attr = prim.GetAttribute('xformOp:transform:parameterization')
            op = UsdGeom.XformOp(attr) if attr else xf.AddTransformOp(opSuffix='parameterization')
        op.Set(local)
        xf.SetXformOpOrder([op], reset)
    # Reset poses are an equally authoritative source. Move their orientation
    # and translation together, never task joint positions or robot reset.
    def transform_pose(pose, d):
        q = pose['quaternion_wxyz']
        mat = Gf.Matrix4d().SetRotate(Gf.Quatd(q[0], Gf.Vec3d(*q[1:])))
        mat.SetTranslateOnly(Gf.Vec3d(*pose['position']))
        result = mat * d
        quat = result.ExtractRotationQuat()
        pose['position'] = list(result.ExtractTranslation())
        pose['quaternion_wxyz'] = [quat.GetReal(), *quat.GetImaginary()]
    for path, pose in cfg.get('initial_object_poses', {}).items():
        transform_pose(pose, motion(path))
    for pose in cfg.get('task_articulations', []):
        transform_pose(pose, motion(pose['prim_path']))
    stage.GetRootLayer().Save()
    write(bundle / 'isaacsim.json', cfg)


def prepare(base, output, changes, gateway_port, server_port, interface=None):
    base, output = Path(base).resolve(strict=True), Path(output).resolve()
    if output.exists():
        if validate_parameterized(output, base=base, changes=changes):
            return output
        raise FileExistsError(output)
    if not 1 <= gateway_port <= 65535 or not 1 <= server_port <= 65535 or gateway_port == server_port:
        raise ValueError('distinct valid gateway and server ports required')
    trial = read(base / 'trial.json')
    if gateway_port == trial['gateway']['port'] or server_port == trial['vla']['port']:
        raise ValueError('variant must use different ports from its base')
    source = Path(trial['environment']['scene']).resolve(strict=True)
    if output.is_relative_to(source):
        raise ValueError('output cannot be inside the source episode')
    # Check the authoritative episode seal, not historical rollout artifacts.
    for line in (source/'SHA256SUMS').read_text().splitlines():
        expected, member = line.split(maxsplit=1)
        path = (source/member.lstrip('*')).resolve(strict=True)
        if not path.is_relative_to(source) or digest(path) != expected:
            raise ValueError(f'source checksum mismatch: {member}')
    spec = read(interface or source / 'parameterization.json')
    validate_changes(spec, changes)
    output.mkdir(parents=True)
    try:
        bundle = output / 'episode_000000'
        shutil.copytree(source, bundle)  # copy bytes, never hard links
        write(bundle / 'parameterization.json', spec)
        edit_stage(bundle, spec, changes)
        from robots.arx.contracts import load_task_manifest
        from robots.arx.isaacsim_scene import load_isaac_scene
        from robots.arx.mujoco_mapping import MujocoMapping
        load_task_manifest(bundle/'task.yaml')
        load_isaac_scene(bundle/'isaacsim.json')
        MujocoMapping.from_json(bundle/'mapping.json')
        limits = read(trial['gateway']['runtime_limits'])
        write(output / 'runtime_limits.json', limits)
        for key, name in [('scene', None), ('mapping', 'mapping.json'), ('task', 'task.yaml'), ('model_contract', 'pi05_backend.json')]:
            trial['environment'][key] = str(bundle / name if name else bundle)
        trial['gateway'].update(port=gateway_port, runtime_limits=str(output / 'runtime_limits.json'))
        trial['vla']['port'] = server_port
        trial['trial_id'] = output.name
        write(output / 'trial.json', trial)
        write(output / 'parameterization_applied.json', {'base': str(base), 'base_scene_sha256': digest(source / 'scene.usd'),
              'changes': changes, 'units': 'world metres and degrees; deltas relative to immediate base',
              'adapter_sha256': digest(Path(__file__))})
        reseal(output)
        from robots.arx.gateway.policy import load_policy_contract
        from robots.arx.pi05.execution import load_execution
        load_execution(load_policy_contract(bundle/'pi05_backend.json')).environment_options(
            bundle, bundle/'mapping.json', bundle/'task.yaml', 'isaacsim')
        write(output / 'PARAMETERIZED.json', {
            'status': 'parameterized', 'bundle': str(bundle),
            'execution_lock_sha256': digest(output/'execution.lock.json')})
    except BaseException as exc:
        for marker in (output/'READY.json', output/'PARAMETERIZED.json'):
            if marker.exists():
                marker.unlink()
        write(output / 'FAILED.json', {'error': f'{type(exc).__name__}: {exc}'})
        raise
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True, help='converted or previously parameterized root containing trial.json')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--changes', type=Path, required=True)
    p.add_argument('--interface', type=Path, help='explicit migration input for older bundles')
    p.add_argument('--gateway-port', type=int, required=True)
    p.add_argument('--server-port', type=int, required=True)
    a = p.parse_args()
    app = None
    try:
        try:
            from pxr import Usd  # noqa: F401
        except ImportError:
            from robots.arx.isaacsim_gpu import (configure_isaac_app_gpu,
                                                 consume_isaac_gpu_selection)
            selected_gpu = consume_isaac_gpu_selection()
            app_config = {'headless': True}
            configure_isaac_app_gpu(app_config, selected_gpu)
            from isaacsim import SimulationApp
            app = SimulationApp(app_config)
        result = prepare(a.base, a.output, read(a.changes), a.gateway_port, a.server_port, a.interface)
        print(json.dumps({'status': 'ready', 'output': str(result)}))
    finally:
        if app:
            app.close()


if __name__ == '__main__':
    main()
