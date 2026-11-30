"""External side-front RGB camera copied from the validated Isaac renderer."""

from __future__ import annotations

import math

import numpy as np


class SideFrontObserver:
    def __init__(self, session, resolution=(960, 720), *, azimuth_deg=55,
                 elevation_deg=20, padding=1.2):
        from pxr import Gf, UsdGeom, UsdPhysics
        import omni.replicator.core as rep

        self.session = session
        self.resolution = tuple(map(int, resolution))
        self.path = "/World/ExportSideFront"
        stage = session.stage
        if stage.GetPrimAtPath(self.path).IsValid():
            raise ValueError(f"side-front camera already exists: {self.path}")
        cache = UsdGeom.BBoxCache(0.0, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        root = session.config["articulation_prim"].rstrip("/")
        edges = []
        for prim in stage.Traverse():
            if prim.IsA(UsdPhysics.Joint):
                joint = UsdPhysics.Joint(prim)
                bodies = [str(path) for rel in (joint.GetBody0Rel(), joint.GetBody1Rel())
                          for path in rel.GetTargets()]
                edges.append(set(bodies))
        connected = {path for edge in edges for path in edge
                     if path == root or path.startswith(root + "/")}
        connected.add(root)
        while True:
            expanded = connected.union(*(edge for edge in edges if edge & connected))
            if expanded == connected:
                break
            connected = expanded
        bounds = []
        for path in sorted(connected):
            prim = stage.GetPrimAtPath(path)
            if prim.IsValid():
                box = cache.ComputeWorldBound(prim).ComputeAlignedBox()
                if not box.IsEmpty():
                    bounds.append((np.asarray(box.GetMin()), np.asarray(box.GetMax())))
        if not bounds:
            raise ValueError("robot has no renderable bounds for side-front view")
        minimum = np.min([pair[0] for pair in bounds], axis=0)
        maximum = np.max([pair[1] for pair in bounds], axis=0)
        center = (minimum + maximum) / 2
        extent = maximum - minimum
        width, height = self.resolution
        aspect = width / height
        fov_y = math.radians(45)
        fov_x = 2 * math.atan(math.tan(fov_y / 2) * aspect)
        radius = max(float(np.linalg.norm(extent) / 2), 0.1)
        distance = padding * radius / math.sin(min(fov_x, fov_y) / 2)
        azimuth, elevation = map(math.radians, (azimuth_deg, elevation_deg))
        direction = np.array([-math.cos(elevation) * math.cos(azimuth),
                              -math.cos(elevation) * math.sin(azimuth), math.sin(elevation)])
        eye = center + distance * direction
        camera = UsdGeom.Camera.Define(stage, self.path)
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*center), Gf.Vec3d(0, 0, 1))
        UsdGeom.Xformable(camera).AddTransformOp().Set(view.GetInverse())
        camera.CreateHorizontalApertureAttr(36.0)
        camera.CreateVerticalApertureAttr(36.0 / aspect)
        camera.CreateFocalLengthAttr(18.0 / math.tan(fov_x / 2))
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, distance + max(float(np.linalg.norm(extent)) * 4, 1.0)))
        self.product = rep.create.render_product(self.path, self.resolution)
        self.annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        self.annotator.attach([self.product])
        for _ in range(8):
            rep.orchestrator.step(rt_subframes=8, delta_time=0.0, pause_timeline=False)
        self.camera = {"prim": self.path, "eye_world_m": eye.tolist(),
                       "focus_world_m": center.tolist(),
                       "bounds_world_m": [minimum.tolist(), maximum.tolist()],
                       "resolution": list(self.resolution), "azimuth_deg": azimuth_deg,
                       "elevation_deg": elevation_deg, "padding": padding}

    def capture(self):
        import omni.replicator.core as rep
        rep.orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=False)
        image = np.asarray(self.annotator.get_data())
        if image.ndim != 3 or image.shape[:2] != (self.resolution[1], self.resolution[0]) or image.shape[2] < 3:
            raise RuntimeError(f"unexpected side-front render shape: {image.shape}")
        frame = np.asarray(image[..., :3], dtype=np.uint8).copy()
        if frame.std() < 1:
            raise RuntimeError("side-front render is blank or nearly uniform")
        return frame
