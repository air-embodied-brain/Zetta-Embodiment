"""Update authored whiteboard ink from live sponge contact in Isaac Sim."""
import numpy as np


class WipeContactInk:
    def __init__(self, path, stage, world, eraser):
        import cv2
        import omni.physx
        from pxr import PhysicsSchemaTools, UsdGeom

        self.cv = cv2
        self.decode_path = PhysicsSchemaTools.intToSdfPath
        self.world = world
        self.eraser = eraser
        self.panel = '/Task/Whiteboard/EnamelPanel'
        self.mesh = UsdGeom.Mesh.Get(stage, '/Task/Whiteboard/ContactInk')
        self.subsets = [UsdGeom.Subset.Get(stage, f'{self.mesh.GetPath()}/Opacity{i}') for i in range(3)]
        if not self.mesh or not all(self.subsets):
            raise ValueError('Whiteboard ink geometry is missing')
        with np.load(path, allow_pickle=False) as saved:
            self.initial = saved['alpha'].copy()
            self.width, self.height, self.z0 = (float(saved[k]) for k in ('width', 'height', 'z0'))
            self.board_inverse = np.linalg.inv(saved['board'])
        self.alpha = self.initial.copy()
        self._remaining_cells = None
        self.initial_ink = int(np.count_nonzero(self.initial >= 30))
        self.pending = []
        self.previous_contact = None
        self.last_panel_contact_time = None
        self.last_panel_contact_yz = None
        self.dirty = False
        self.subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self.contact)

    def reset(self):
        self.alpha[:] = self.initial
        self._remaining_cells = None
        self.pending.clear()
        self.previous_contact = None
        self.last_panel_contact_time = None
        self.last_panel_contact_yz = None
        self.dirty = True

    def contact(self, headers, data):
        points = []
        for event in headers:
            paths = [str(self.decode_path(key)) for key in
                     (event.actor0, event.actor1, event.collider0, event.collider1)]
            if not any(path.startswith(self.eraser) for path in paths):
                continue
            if not any(path.startswith(self.panel) for path in paths):
                continue
            stop = event.contact_data_offset + event.num_contact_data
            for index in range(event.contact_data_offset, stop):
                point = data[index]
                if np.linalg.norm(point.impulse) > 1e-6:
                    local = self.board_inverse @ np.r_[list(point.position), 1.]
                    points.append(local[1:3])
        if not points:
            return
        now = float(self.world.current_time)
        self.last_panel_contact_time = now
        center = np.mean(points, axis=0)
        self.last_panel_contact_yz = center.tolist()
        previous = self.previous_contact
        self.pending.extend(points)
        if previous is None or now - previous[0] > .10:
            self.previous_contact, self.pending = (now, center), points
            return
        distance = float(np.linalg.norm(center - previous[1]))
        if distance < .001:
            return
        self.previous_contact = (now, center)
        if distance > .030:
            self.pending = points
            return
        scale = self.alpha.shape[0] - 1
        for y, z in self.pending:
            pixel = (round((y / self.width + .5) * scale), round((z - self.z0) / self.height * scale))
            self.cv.ellipse(self.alpha, pixel, (11, 13), 0, 0, 360, 0, -1)
        self.pending.clear()
        self._remaining_cells = None
        self.dirty = True

    def remaining_fraction(self):
        """Fraction of the originally visible ink area that remains visible."""
        if not self.initial_ink:
            raise ValueError("Whiteboard scoring requires nonempty initial visible ink")
        return float(np.count_nonzero(self.alpha >= 30) / self.initial_ink)

    def remaining_cells(self):
        """Expose measured ink centroids in 14 mm board-plane cells."""
        if self._remaining_cells is None:
            rows, cols = np.nonzero(self.alpha >= 30)
            scale = self.alpha.shape[0] - 1
            yz = np.column_stack(((cols / scale - .5) * self.width,
                                  self.z0 + rows / scale * self.height))
            groups = np.floor(yz / .014).astype(int)
            _, inverse, counts = np.unique(groups, axis=0, return_inverse=True, return_counts=True)
            centers = np.column_stack([np.bincount(inverse, weights=coord) / counts for coord in yz.T])
            self._remaining_cells = {"cell_size_m": .014, "centroids_yz_m": centers.tolist(),
                                     "pixel_counts": counts.tolist()}
        return self._remaining_cells

    def flush(self):
        if not self.dirty:
            return
        opacity = np.digitize(self.alpha, [30, 75, 145])
        rows, cols = np.nonzero(opacity)
        count = len(rows)
        size = self.alpha.shape[0]
        u = (cols / size - .5) * self.width
        z = self.z0 + rows / size * self.height
        du, dz = self.width / size, self.height / size
        xyz = np.empty((count, 4, 3), dtype=np.float32)
        xyz[:, :, 0] = .0001
        xyz[:, :, 1] = np.column_stack([u, u + du, u + du, u])
        xyz[:, :, 2] = np.column_stack([z, z, z + dz, z + dz])
        self.mesh.GetPointsAttr().Set(xyz.reshape(-1, 3))
        self.mesh.GetFaceVertexCountsAttr().Set([4] * count)
        self.mesh.GetFaceVertexIndicesAttr().Set(np.arange(4 * count, dtype=np.int32))
        ids = opacity[rows, cols]
        for number, subset in enumerate(self.subsets, 1):
            subset.GetIndicesAttr().Set(np.flatnonzero(ids == number).astype(np.int32))
        self.dirty = False

    def close(self):
        self.subscription = None

