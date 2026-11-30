"""Author native collision shapes in an anonymous replay session layer."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def install_native_inertias(urdf, native_body):
    from pxr import UsdPhysics, Gf
    from scipy.spatial.transform import Rotation
    for link in ET.parse(urdf).getroot().findall('link'):
        inertial = link.find('inertial')
        if inertial is None:
            raise ValueError('Missing native inertia: '+link.get('name'))
        values = inertial.find('inertia')
        inertia = np.array([
            [float(values.get(k)) for k in ('ixx', 'ixy', 'ixz')],
            [float(values.get(k)) for k in ('ixy', 'iyy', 'iyz')],
            [float(values.get(k)) for k in ('ixz', 'iyz', 'izz')]])
        origin = inertial.find('origin')
        xyz = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ') if origin is not None else np.zeros(3)
        rpy = np.fromstring(origin.get('rpy', '0 0 0'), sep=' ') if origin is not None else np.zeros(3)
        rot = Rotation.from_euler('xyz', rpy).as_matrix()
        diagonal, axes = np.linalg.eigh(rot@inertia@rot.T)
        mass = float(inertial.find('mass').get('value'))
        if mass <= 0 or np.any(diagonal <= 0) or not np.isfinite([mass, *diagonal, *xyz]).all():
            raise ValueError('Invalid native mass/inertia: '+link.get('name'))
        if np.linalg.det(axes) < 0:
            axes[:, 0] *= -1
        q = Rotation.from_matrix(axes).as_quat(scalar_first=True)
        api = UsdPhysics.MassAPI.Apply(native_body(link.get('name')))
        api.CreateMassAttr(mass)
        api.CreateCenterOfMassAttr(Gf.Vec3f(*xyz.tolist()))
        api.CreateDiagonalInertiaAttr(Gf.Vec3f(*diagonal.tolist()))
        api.CreatePrincipalAxesAttr(Gf.Quatf(float(q[0]), Gf.Vec3f(*q[1:].tolist())))


def reset_link_transforms(stage, urdf, native_body, positions):
    """Initialize a constraint-consistent URDF pose before creating the solver.

    Generated USD files can contain cached link transforms from a previous replay.
    Setting only DOF coordinates leaves those transforms inconsistent at startup.
    """
    from pxr import UsdGeom, Gf
    from scipy.spatial.transform import Rotation
    tree = ET.parse(urdf).getroot()
    joints = tree.findall('joint')
    children = {j.find('child').get('link') for j in joints}
    roots = {l.get('name') for l in tree.findall('link')} - children
    if len(roots) != 1:
        raise ValueError('Expected one native URDF root')
    root = roots.pop()
    cache = UsdGeom.XformCache()
    transforms = {root: np.array(cache.GetLocalToWorldTransform(native_body(root))).T}
    pending = list(joints)
    while pending:
        before = len(pending)
        for joint in pending[:]:
            parent, child = [joint.find(n).get('link') for n in ('parent', 'child')]
            if parent not in transforms:
                continue
            origin = joint.find('origin')
            t = np.eye(4)
            if origin is not None:
                t[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
                t[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
            motion = np.eye(4)
            if joint.get('type') != 'fixed':
                axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
                axis = axis/np.linalg.norm(axis)
                value = positions.get(joint.get('name'), 0.)
                if joint.get('type') == 'prismatic':
                    motion[:3, 3] = axis*value
                else:
                    motion[:3, :3] = Rotation.from_rotvec(axis*value).as_matrix()
            transforms[child] = transforms[parent] @ t @ motion
            pending.remove(joint)
        if len(pending) == before:
            raise ValueError('Disconnected native URDF')
    # Resolve parent transforms from intended robot poses when bodies are nested.
    by_path = {str(native_body(n).GetPath()): t for n, t in transforms.items()}
    corrections = {}
    for name, world in transforms.items():
        prim = native_body(name)
        old = np.array(cache.GetLocalToWorldTransform(prim)).T
        corrections[name] = float(np.max(np.abs(world-old)))
        parent = prim.GetParent()
        parent_world = by_path.get(str(parent.GetPath()), np.array(cache.GetLocalToWorldTransform(parent)).T)
        local = np.linalg.inv(parent_world) @ world
        xf = UsdGeom.Xformable(prim)
        xf.ClearXformOpOrder()
        xf.AddTransformOp(opSuffix='physical_reset').Set(Gf.Matrix4d(*local.T.ravel().tolist()))
    return corrections


def mesh_path(urdf, filename):
    path = (Path(urdf).parent/filename).resolve()
    if path.is_file():
        return path
    # The supplied source URDF was moved from urdf/ to the asset root without
    # changing ../meshes references. Resolve that known layout explicitly.
    if filename.startswith('../meshes/'):
        path = Path(urdf).parent/filename[3:]
        if path.is_file():
            return path
    raise ValueError(f'Missing native URDF collision mesh: {filename}')


def filter_mechanical_neighbors(urdf, native_body):
    """Match fixed-link merging without losing camera attachment link identities."""
    from pxr import UsdPhysics
    tree = ET.parse(urdf).getroot()
    names = [l.get('name') for l in tree.findall('link')]
    cluster = {n: n for n in names}
    joints = tree.findall('joint')
    for joint in joints:
        if joint.get('type') != 'fixed':
            continue
        p, c = [joint.find(n).get('link') for n in ('parent', 'child')]
        old, new = cluster[c], cluster[p]
        cluster = {n: new if group == old else group for n, group in cluster.items()}
    neighbors = {frozenset((cluster[j.find('parent').get('link')],
                            cluster[j.find('child').get('link')])) for j in joints}
    filtered = []
    for i, a in enumerate(names):
        for b in names[i+1:]:
            if cluster[a] == cluster[b] or frozenset((cluster[a], cluster[b])) in neighbors:
                UsdPhysics.FilteredPairsAPI.Apply(native_body(a)).CreateFilteredPairsRel().AddTarget(native_body(b).GetPath())
                filtered.append([a, b])
    return filtered


def install_collisions(stage, urdf, native_body):
    from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, Gf
    from scipy.spatial.transform import Rotation
    import trimesh
    result = []
    for link in ET.parse(urdf).getroot().findall('link'):
        parent = native_body(link.get('name'))
        # Replace previous robot collision approximations only in the session.
        for prim in Usd.PrimRange(parent):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        for i, collision in enumerate(link.findall('collision')):
            geometry = collision.find('geometry')
            path = str(parent.GetPath())+f'/physical_collision_{i}'
            mesh = geometry.find('mesh')
            if mesh is not None:
                loaded = trimesh.load(mesh_path(urdf, mesh.get('filename')), force='mesh', process=False)
                vertices = np.array(loaded.vertices) * np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
                ob = UsdGeom.Mesh.Define(stage, path)
                ob.CreatePointsAttr(vertices.astype('float32').tolist())
                ob.CreateFaceVertexCountsAttr([3]*len(loaded.faces))
                ob.CreateFaceVertexIndicesAttr(loaded.faces.ravel().tolist())
                ob.CreateSubdivisionSchemeAttr('none')
                # These CAD meshes contain housings and disconnected components;
                # one hull can fill large empty spaces and create false contacts.
                UsdPhysics.MeshCollisionAPI.Apply(ob.GetPrim()).CreateApproximationAttr('convexDecomposition')
                decomp = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(ob.GetPrim())
                decomp.CreateMaxConvexHullsAttr(12 if 'catch' in link.get('name') else 64)
                decomp.CreateHullVertexLimitAttr(32 if 'catch' in link.get('name') else 64)
            elif geometry.find('box') is not None:
                ob = UsdGeom.Cube.Define(stage, path)
                ob.CreateSizeAttr(1.)
            elif geometry.find('sphere') is not None:
                ob = UsdGeom.Sphere.Define(stage, path)
                ob.CreateRadiusAttr(float(geometry.find('sphere').get('radius')))
            elif geometry.find('cylinder') is not None:
                ob = UsdGeom.Cylinder.Define(stage, path)
                ob.CreateRadiusAttr(float(geometry.find('cylinder').get('radius')))
                ob.CreateHeightAttr(float(geometry.find('cylinder').get('length')))
                ob.CreateAxisAttr('Z')
            else:
                raise ValueError(f'Unsupported collision geometry: {link.get("name")}')
            origin = collision.find('origin')
            xyz = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ') if origin is not None else np.zeros(3)
            rpy = np.fromstring(origin.get('rpy', '0 0 0'), sep=' ') if origin is not None else np.zeros(3)
            matrix = np.eye(4)
            matrix[:3, :3] = Rotation.from_euler('xyz', rpy).as_matrix()
            matrix[:3, 3] = xyz
            xf = UsdGeom.Xformable(ob)
            xf.ClearXformOpOrder()
            xf.AddTransformOp().Set(Gf.Matrix4d(*matrix.T.ravel().tolist()))
            if geometry.find('box') is not None:
                xf.AddScaleOp().Set(Gf.Vec3f(*map(float, geometry.find('box').get('size').split())))
            UsdGeom.Imageable(ob).CreateVisibilityAttr('invisible')
            UsdPhysics.CollisionAPI.Apply(ob.GetPrim()).CreateCollisionEnabledAttr(True)
            PhysxSchema.PhysxCollisionAPI.Apply(ob.GetPrim()).CreateContactOffsetAttr(.001)
        result.append(link.get('name'))
    return result


def weld_prismatic_joint(prim, value):
    """Lock a native slider using the same frame convention as deployed rollouts."""
    from pxr import Gf, UsdPhysics, PhysxSchema
    joint = UsdPhysics.PrismaticJoint(prim)
    if not joint:
        raise ValueError('Expected a prismatic joint: '+str(prim.GetPath()))
    axis = {'X': Gf.Vec3d(1, 0, 0), 'Y': Gf.Vec3d(0, 1, 0), 'Z': Gf.Vec3d(0, 0, 1)}[joint.GetAxisAttr().Get()]
    rotation = joint.GetLocalRot0Attr().Get()
    position = Gf.Vec3d(joint.GetLocalPos0Attr().Get())
    position += Gf.Rotation(Gf.Quatd(rotation)).TransformDir(axis*float(value))
    # Type override is authored in the anonymous session, preserving source USD.
    prim.SetTypeName('PhysicsFixedJoint')
    prim.RemoveAPI(UsdPhysics.DriveAPI, 'linear')
    prim.RemoveAPI(PhysxSchema.JointStateAPI, 'linear')
    UsdPhysics.FixedJoint(prim).CreateLocalPos0Attr(Gf.Vec3f(position))


def filter_non_arm_table_contacts(stage, urdf, native_body, table_path='/World/Bodies/table'):
    """Exclude only body/table pairs; retain arms, fingers and other object pairs."""
    from pxr import UsdPhysics
    table = stage.GetPrimAtPath(table_path)
    if not table:
        raise ValueError('Body/table filtering requires '+table_path)
    colliders = [p.GetPath() for p in stage.Traverse()
                 if p.HasAPI(UsdPhysics.CollisionAPI) and p.GetPath().HasPrefix(table.GetPath())
                 and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False]
    if not colliders:
        raise ValueError('No enabled table colliders found')
    excluded = []
    for link in ET.parse(urdf).getroot().findall('link'):
        name = link.get('name')
        if name.startswith(('left_arm_', 'right_arm_')):
            continue
        body = native_body(name)
        rel = UsdPhysics.FilteredPairsAPI.Apply(body).CreateFilteredPairsRel()
        for path in colliders:
            rel.AddTarget(path)
            excluded.append([str(body.GetPath()), str(path)])
    return excluded
