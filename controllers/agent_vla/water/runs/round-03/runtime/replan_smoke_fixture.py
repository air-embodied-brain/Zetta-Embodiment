"""Isolated Isaac fixture for a real cooked collision during a return preview."""
import numpy as np

from water_rules import CupRollback, action, check_left_clearance, position, relative_tool

class ReplanSmokeFixture(CupRollback):
    def __init__(self, owner, initial):
        super().__init__(owner, initial, [initial.left_wrist])
        direction = position(initial.left_wrist)-position(initial.cup)
        direction[2] = 0.
        self.away = direction / np.linalg.norm(direction)
        self.setup_phase = 0
        self.obstacle = False

    def next(self, commit, obs, receipt):
        sample=self.owner.sample(commit, obs)
        if self.setup_phase == 0:
            self.setup_phase = 1
            return action("arx.set_gripper", {"arm":"left","opening":.75,"max_steps":60},
                          "smoke fixture: partially close away from the cup",sample.metrics())
        if self.setup_phase <= 4:
            self.setup_phase += 1
            return action("arx.move_eef", relative_tool(self.owner.env,"left",.0095*self.away),
                          "smoke fixture: separate a recorded target from the current wrist",sample.metrics())
        if self.setup_phase == 5:
            self.setup_phase = 6
            return super().next(commit,obs,None)
        return super().next(commit,obs,receipt)

    def validate_plan(self,tool,backend,plan,planner):
        if self.setup_phase < 6:
            check_left_clearance(backend.env,plan,tool,planner,self.owner.core._record)
        else:
            super().validate_plan(tool,backend,plan,planner)

    def qualify(self, sample, opening=None, opening_planner=None, *, replan=False):
        result = super().qualify(sample,opening,opening_planner,replan=replan)
        if result and opening is None and not replan and not self.obstacle and self.route=="direct":
            self.author_stock_path_blocker()
        return result

    def author_stock_path_blocker(self):
        from pxr import Gf, UsdGeom, UsdPhysics
        from convex_clearance import hull_parts

        env, record = self.owner.env, self.owner.core._record
        geometry = env.physics_diagnostics()
        fingers = geometry["left_finger_poses"]
        direction = -self.away
        support = []
        for path in fingers:
            root = env._stage.GetPrimAtPath(path)
            for prim in env._stage.Traverse():
                name = str(prim.GetPath())
                if not name.startswith(str(root.GetPath())+"/") or not prim.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                frame = env._world_matrix(prim,"fixture left finger").T
                for vertices,_ in hull_parts(env._stage,name):
                    points = vertices @ frame[:3,:3].T + frame[:3,3]
                    projection = points @ direction
                    farthest = float(max(projection))
                    face = points[projection>=farthest-.001].mean(axis=0)
                    support.append((farthest,face,name))
        _,face,finger = max(support,key=lambda row:row[0])
        center = face + .004*direction
        cube = UsdGeom.Cube.Define(env._stage,"/World/PourWaterStockReturnSmokeBlocker")
        cube.CreateSizeAttr(.003)
        cube.AddTranslateOp().Set(Gf.Vec3d(*center))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        self.obstacle = True
        record("left_stock_smoke_blocker",{"prim":str(cube.GetPath()),"finger_collider":finger,
                                         "center_world_m":center.tolist(),"size_m":.003})
