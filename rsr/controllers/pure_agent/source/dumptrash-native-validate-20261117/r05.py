import importlib.util
import json
from pathlib import Path

import numpy as np
from api.runtime import Context

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('native_r04', ROOT / 'code/dumptrash_native_r04/controller.py')
r04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r04)
Checkpoint = r04.Checkpoint


class OrientingTrial(r04.ReconciledTrial):
    yaw = 0.0

    def inventory(self):
        papers=super().inventory()
        # A single separated piece at the table edge is easier to secure before a
        # neighboring pair can push it out of reach.
        def clearance(paper):
            return min(np.linalg.norm(paper[:2]-other[:2]) for other in papers if other is not paper)
        return sorted(papers,key=clearance,reverse=True)

    def change_jaw_angle(self, target):
        angle = target-self.yaw
        if abs(angle) < .01:
            return
        before = np.asarray(self.state['eef']['left']['pose_world']['quaternion_wxyz'])
        self.ctx.value('arx_move_eef', arm='left', frame='world', delta_xyz_m=[0,0,0],
                       delta_rotvec_rad=[0,0,angle],speed_m_s=.075)
        self.observe()
        after = np.asarray(self.state['eef']['left']['pose_world']['quaternion_wxyz'])
        measured = 2*np.arccos(np.clip(abs(np.dot(before,after)),0.,1.))
        if abs(measured-abs(angle)) > .11:
            raise Checkpoint('Wrist did not achieve the requested jaw angle')
        self.record('jaw_angle', target=target, measured_change=float(measured))
        self.yaw=target

    def pickup(self, paper, offset, pitch):
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        x,y,z = offset
        return super().pickup(paper,[c*x-s*y,s*x+c*y,z],pitch)

    def recover(self, target, other):
        for attempt,(yaw,z) in enumerate(((0.,.103),(-.45,.106),(.40,.106),(-.72,.112)),1):
            self.grip(1)
            self.move([0,0,.035])
            candidates = self.survey(len(other)+1, ('left_rgb','front_rgb','right_rgb'))
            candidates = [p for p in candidates if np.linalg.norm(p[:2]-target[:2]) < .26]
            if not candidates:
                break
            target = min(candidates,key=lambda p:np.linalg.norm(p[:2]-target[:2]))
            try:
                self.change_jaw_angle(yaw)
                self.record('yaw_regrasp',attempt=attempt,point=target.tolist(),angle=yaw)
                if self.pickup(target,[-.005,-.098,z],0):
                    return target
            except RuntimeError as error:
                if 'IK did not converge' not in str(error):
                    raise
                self.observe()
        self.change_jaw_angle(0.)
        raise Checkpoint('No measured lift after varying calibrated approach and jaw angle')

    def dispose(self, paper, number):
        super().dispose(paper,number)
        self.change_jaw_angle(0.)


if __name__=='__main__':
    with Context() as ctx:
        trial=OrientingTrial(ctx)
        try:
            trial.run_all()
        except (Checkpoint,RuntimeError) as error:
            trial.record('needs_agent',reason=str(error))
        finally:
            trial.record('usage',**r04.r03.baseline.single.vlm.usage())
            ctx.write_text('output/native-controller-report.json',json.dumps(trial.report,indent=2))
