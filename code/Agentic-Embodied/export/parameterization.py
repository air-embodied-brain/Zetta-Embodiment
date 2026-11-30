"""Task-agnostic contract validation and USD edits extracted from the native parameterizer."""

from __future__ import annotations

import json

import math

from pathlib import Path

AXES = ('x', 'y', 'z')

def read(path):
    return json.loads(Path(path).read_text())

def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')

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

def validate_fixed_prims(config, spec, changes):
    """Scene-owned fixed supports cannot be unlocked by a caller-supplied contract."""
    parents = validate_interface(spec)
    fixed = config.get('fixed_parameterization_prims', [])
    for name, obj in spec['objects'].items():
        if not any(p == f or p.startswith(f + '/') or f.startswith(p + '/')
                   for p in obj['prim_paths'] for f in fixed):
            continue
        node = name
        while node is not None:
            change = changes.get(node, {})
            if any(float(v) != 0 for field in ('translation_m', 'rotation_deg')
                   for v in change.get(field, [0, 0, 0])):
                raise ValueError('Scene support is fixed and cannot be parameterized: ' + name)
            node = parents.get(node)

def edit_stage(bundle, spec, changes):
    parents = validate_interface(spec)
    validate_fixed_prims(read(bundle / 'isaacsim.json'), spec, changes)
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
