"""Portable PhysX fluid reset data; Isaac imports stay behind runtime methods."""
from pathlib import Path

import numpy as np


def load_particle_resets(root, entries):
    root = Path(root).resolve()
    result = []
    for entry in entries:
        for key in ("system_prim", "particles_prim"):
            if not isinstance(entry.get(key), str) or not entry[key].startswith("/"):
                raise ValueError(f"particle fluid {key} must be an absolute prim path")
        path = (root / entry["reset_file"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("particle fluid reset_file escapes scene bundle")
        with np.load(path, allow_pickle=False) as data:
            positions = data["positions"].copy()
            velocities = data["velocities"].copy()
        if (positions.ndim != 2 or positions.shape[1:] != (3,)
                or not len(positions) or velocities.shape != positions.shape
                or any(a.dtype.kind != "f" or not np.isfinite(a).all()
                       for a in (positions, velocities))):
            raise ValueError("particle fluid reset requires finite floating Nx3 positions and velocities")
        result.append((entry, positions, velocities))
    return result


def restore_particles(stage, resets):
    from pxr import PhysxSchema, UsdGeom, Vt

    for entry, positions, velocities in resets:
        system = stage.GetPrimAtPath(entry["system_prim"])
        prim = stage.GetPrimAtPath(entry["particles_prim"])
        api = PhysxSchema.PhysxParticleSetAPI(prim)
        binding = PhysxSchema.PhysxParticleAPI(prim)
        if (not system.IsA(PhysxSchema.PhysxParticleSystem) or not api
                or not api.GetFluidAttr().Get()
                or list(map(str, binding.GetParticleSystemRel().GetTargets())) != [entry["system_prim"]]):
            raise ValueError(f"invalid PhysX fluid binding: {entry['particles_prim']}")
        if prim.IsA(UsdGeom.PointInstancer):
            particles = UsdGeom.PointInstancer(prim)
            indices = particles.GetProtoIndicesAttr().Get()
            if len(indices) != len(positions):
                raise ValueError("authored particle prototype count differs from reset population")
            particles.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(positions.astype(np.float32)))
        elif prim.IsA(UsdGeom.Points):
            particles = UsdGeom.Points(prim)
            particles.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(positions.astype(np.float32)))
        else:
            raise ValueError("fluid particles must be a PointInstancer or Points")
        particles.GetVelocitiesAttr().Set(Vt.Vec3fArray.FromNumpy(velocities.astype(np.float32)))
