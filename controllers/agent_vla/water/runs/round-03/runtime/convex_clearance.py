"""Test intersections of the PhysX-cooked collider parts at projected poses."""
from itertools import product
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

def hull_parts(stage, path):
    from omni.physx import get_physx_cooking_interface
    from omni.physx.bindings._physx import PhysxCollisionRepresentationResult
    from pxr import PhysicsSchemaTools, UsdGeom, UsdUtils

    prim = stage.GetPrimAtPath(path)
    if prim.IsA(UsdGeom.Cube):
        extent = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
        points = [np.array(list(product((-extent, extent), repeat=3)))]
    elif prim.IsA(UsdGeom.Mesh):
        received = []
        def callback(status, convexes):
            if status == PhysxCollisionRepresentationResult.RESULT_VALID:
                received.extend(np.array([(v.x, v.y, v.z) for v in item.vertices]) for item in convexes)
        get_physx_cooking_interface().request_convex_collision_representation(
            stage_id=UsdUtils.StageCache.Get().GetId(stage).ToLongInt(),
            collision_prim_id=PhysicsSchemaTools.sdfPathToInt(path),
            run_asynchronously=False, on_result=callback)
        if not received:
            raise ValueError(f"no PhysX convex collision representation for {path}")
        points = received
    else:
        raise ValueError(f"no collision geometry qualifier for {path} ({prim.GetTypeName()})")
    return [(p, ConvexHull(p).equations) for p in points]

def project(parts, world):
    inverse = np.linalg.inv(world[:3,:3])
    translation = world[:3,3]
    shapes = []
    for vertices, planes in parts:
        points = vertices @ world[:3,:3].T + translation
        normals = planes[:,:3] @ inverse
        limits = normals @ translation - planes[:,3]
        shapes.append((points.min(axis=0),points.max(axis=0),normals,limits))
    return shapes

def parts_overlap(first, second):
    for lo,hi,A,b in first:
        for lo2,hi2,C,d in second:
            if np.any(hi < lo2) or np.any(hi2 < lo):
                continue
            # Convex parts intersect exactly when their halfspace system has
            # a feasible point. Recenter to avoid large world-coordinate offsets.
            origin=(np.maximum(lo,lo2)+np.minimum(hi,hi2))/2
            matrix=np.vstack([A,C])
            target=np.r_[b,d]-matrix@origin
            solution=linprog([0.,0.,0.], A_ub=matrix, b_ub=target,
                             bounds=[(None,None)]*3, method="highs")
            if solution.status == 0:
                return True
            if solution.status != 2:
                raise ValueError(f"convex intersection solver status {solution.status}")
    return False
