"""Read contact, collision geometry, and ink measurements from a live Isaac scene."""

import numpy as np

from robots.arx.manipulation_progress import CHARGE, TRASH, WIPE, ManipulationProgress, inside_paper_bin


class IsaacManipulationProgress:
    def __init__(self, env):
        from isaacsim.core.prims import RigidPrim
        from pxr import Usd, UsdGeom, UsdPhysics

        self.env = env
        success = env.task.success
        self.evaluator = success["evaluator"]
        self.params = success["parameters"]
        self.score = ManipulationProgress(self.evaluator, self.params)
        if self.evaluator == WIPE:
            self.ink = env._wipe_ink
            if self.ink is None:
                raise ValueError("WipeWhiteboard scoring requires live ink")
            return

        roles = env.config.get("task_object_prims", {})
        self.paths = [roles[key] for key in self.score.ids]
        if not self.paths or any(path not in env.config["object_prims"] for path in self.paths):
            raise ValueError("Score objects must be declared dynamic bodies")
        self.hulls = {}
        for key, path in zip(self.score.ids, self.paths):
            root = env._stage.GetPrimAtPath(path)
            inverse = np.linalg.inv(env._world_matrix(root, "score object"))
            meshes = []
            for prim in Usd.PrimRange(root):
                if not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                transform = env._world_matrix(prim, "score collider") @ inverse
                points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
                meshes.append(points @ transform[:3, :3] + transform[3, :3])
            if not meshes:
                raise ValueError(f"Missing score collision geometry: {path}")
            self.hulls[key] = np.concatenate(meshes)

        self.destination = roles.get(self.params.get("destination_id"))
        self.supports = self.params.get("support_prims", [])
        if self.evaluator == CHARGE:
            for path in self.supports:
                if not env._stage.GetPrimAtPath(path).HasAPI(UsdPhysics.CollisionAPI):
                    raise ValueError(f"Missing charger support collider: {path}")
        elif self.evaluator == TRASH:
            bottom = UsdGeom.Mesh.Get(env._stage, f"{self.destination}/BottomCollision")
            wall = UsdGeom.Mesh.Get(env._stage, f"{self.destination}/WallCollision_00")
            self.bin_radius = float(np.linalg.norm(np.asarray(bottom.GetPointsAttr().Get())[:, :2], axis=1).max() / .85)
            self.bin_height = float(np.asarray(wall.GetPointsAttr().Get())[:, 2].max() + .004)

        self.hand_paths = []
        if self.destination:
            for side in ("left", "right"):
                parent = env.config["camera_prims"][f"{side}_rgb"].rsplit("/", 2)[0]
                names = ("left_link6", "left_link7", "left_link8") if side == "left" else (
                         "right_link16", "right_link17", "right_link18")
                for name in names:
                    path = f"{parent}/{name}"
                    if env._stage.GetPrimAtPath(path).IsValid():
                        self.hand_paths.append(path)
            for path in [env.config["gripper_reference_prim"], *env.config["finger_prims"]]:
                if path not in self.hand_paths:
                    self.hand_paths.append(path)
            filters = [*self.supports, *self.hand_paths]
            self.contacts = RigidPrim(
                prim_paths_expr=self.paths, name="task_score_contacts",
                contact_filter_prim_paths_expr=[filters for _ in self.paths],
                track_contact_forces=True, max_contact_count=4096,
            )
            env._world.scene.add(self.contacts)

    def _vertices(self, key, path):
        matrix = self.env._world_matrix(self.env._stage.GetPrimAtPath(path), "score object")
        points = self.hulls[key]
        return matrix[3, :3], points @ matrix[:3, :3] + matrix[3, :3]

    def reset(self):
        if self.evaluator != WIPE:
            self.score.reset({key: float(self._vertices(key, path)[1][:, 2].min())
                              for key, path in zip(self.score.ids, self.paths)})

    def evaluate(self, update):
        if self.evaluator == WIPE:
            return self.score.evaluate_ink(self.ink.remaining_fraction())
        samples = {}
        if self.destination:
            inverse = np.linalg.inv(self.env._world_matrix(
                self.env._stage.GetPrimAtPath(self.destination), "score destination"))
            velocities = np.asarray(self.contacts.get_velocities())
            forces = np.asarray(self.contacts.get_contact_force_matrix(dt=self.env.config["physics_dt"]))
            touches = np.linalg.norm(forces, axis=-1) > 1e-4
            order = {path: index for index, path in enumerate(self.contacts.prim_paths)}
        for key, path in zip(self.score.ids, self.paths):
            center, vertices = self._vertices(key, path)
            resting = False
            if self.destination:
                i = order[path]
                velocity = velocities[i]
                quiet = np.linalg.norm(velocity[:3]) <= .035 and np.linalg.norm(velocity[3:]) <= .7
                released = not np.any(touches[i, len(self.supports):])
                if quiet and released:
                    if self.evaluator == CHARGE:
                        local_center = center @ inverse[:3, :3] + inverse[3, :3]
                        local_vertices = vertices @ inverse[:3, :3] + inverse[3, :3]
                        x, y = local_center[:2]
                        on_side = -.076 < x < 0 if key == "phone" else 0 < x < .076
                        resting = bool(on_side and -.065 < y < .045 and local_vertices[:, 2].min() > .008
                                       and np.any(touches[i, :len(self.supports)]))
                    else:
                        local_vertices = vertices @ inverse[:3, :3] + inverse[3, :3]
                        resting = inside_paper_bin(local_vertices, self.bin_radius, self.bin_height)
            samples[key] = (float(center[2]), float(vertices[:, 2].min()), resting)
        return self.score.evaluate(samples, float(self.env.data.time), self.env._contacts(), update=update)
