import importlib.util
import json
from pathlib import Path

import numpy as np
from api.runtime import Context

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('native_r03', ROOT / 'code/dumptrash_native/controller.py')
r03 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r03)
Checkpoint = r03.Checkpoint


def distinct(points, point, threshold=.034):
    return all(np.linalg.norm(point - prior) > threshold for prior in points)


class ReconciledTrial(r03.NativeTrial):
    def bin_observation(self, expected):
        marks = self.point('left_rgb',
            'Inspect only the opening of the black floor bin. Mark one interior point on each visibly distinct crumpled paper, including small partly occluded pieces beside or under a stack. Never guess a fully occluded piece. If the bin is outside the image or empty, return no points.',
            {'papers': ('separate visible crumpled papers inside the bin, one interior point each', 3)})
        valid = []
        for pixel in marks['papers']:
            try:
                point = self.depth('left_rgb', [pixel])[0]
            except Checkpoint:
                continue
            below = self.bin[2] - point[2]
            if np.linalg.norm(point[:2]-self.bin[:2]) < .116 and .085 < below < .32 and distinct(valid,point,.027):
                valid.append(point)
        self.record('bin_observation',expected=expected,observed=len(valid),surfaces=[p.tolist() for p in valid])
        return valid

    def bin_count(self, count):
        return len(self.bin_observation(count))

    def confirm_bin(self):
        if self.gap < .075:
            self.grip(1)
        if self.gap < .075:
            raise Checkpoint('Bin census requires measured open jaws')
        origin = self.bin + np.array([0,-.098,.745])
        if np.linalg.norm(origin-self.wrist) > .68:
            raise Checkpoint('Bin verification wrist pose is outside the observed workspace')
        self.goal(origin)
        for offset in ([0,0,0],[-.105,.040,.015],[.105,-.012,.025],[-.050,-.078,.032],[.055,.065,.035]):
            try:
                self.goal(origin + offset)
                visible = self.bin_observation(3)
            except RuntimeError as error:
                if 'IK did not converge' not in str(error):
                    raise
                self.observe()
                continue
            if len(visible) == 3:
                return True
        return False

    def recover(self, target, other):
        for attempt, lift_offset in enumerate((.103,.112,.095)):
            self.grip(1)
            table = self.survey(len(other)+1, ('left_rgb','front_rgb','right_rgb'))
            candidates = [p for p in table if np.linalg.norm(p[:2]-target[:2]) < .29]
            if not candidates:
                raise Checkpoint('No reachable paper surface after grasp loss')
            # All remaining papers are task targets. Prefer a separated candidate and
            # re-inventory afterward rather than assigning a new sighting to a stale ID.
            def priority(point):
                neighbors = [np.linalg.norm(point[:2]-p[:2]) for p in table if p is not point]
                clearance = min(neighbors or [.12])
                return np.linalg.norm(point[:2]-target[:2]) - min(clearance,.12)*.65
            target=min(candidates,key=priority)
            self.record('regrasp',attempt=attempt+1,point=target.tolist(),candidates=[p.tolist() for p in table])
            if self.pickup(target,[-.005,-.098,lift_offset],0):
                return target
        raise Checkpoint('No measured lift after three re-localized grasp attempts')

    def run_pending(self, pending, start, initial_pitch=0., held=False):
        for number in range(start,4):
            paper,*remaining=pending
            if number>start:
                self.goal(np.r_[paper[:2]+[-.01,-.10],1.115])
                candidates = self.survey(len(pending), ('left_rgb','front_rgb','right_rgb'))
                if candidates:
                    paper=min(candidates,key=lambda p:np.linalg.norm(p[:2]-self.wrist[:2]))
                    remaining=[p for p in candidates if p is not paper]
                    if len(candidates)<len(pending):
                        remaining.extend(p for p in pending if all(np.linalg.norm(p[:2]-q[:2])>.063 for q in candidates))
                        remaining=remaining[:len(pending)-1]
                elif number == 3 and self.confirm_bin():
                    self.record('complete',deposited=3,reason='fresh multiview bin census after empty table scan')
                    return
                else:
                    raise Checkpoint('Remaining table pieces were not visible')
            stance=float(np.clip(paper[0]+.15,self.carry_x-.045,self.carry_x+.085))
            self.base_x(stance)
            try:
                if not self.pickup(paper,[-.009,-.096,.108],initial_pitch if number==start else 0):
                    paper=self.recover(paper,remaining)
            except Checkpoint as error:
                if number == 3 and self.confirm_bin():
                    self.record('complete',deposited=3,reason='fresh multiview bin census after regrasp checkpoint')
                    return
                raise error
            try:
                self.dispose(paper,number)
            except Checkpoint as error:
                if number == 3 and self.confirm_bin():
                    self.record('complete',deposited=3,reason='fresh multiview bin census after delivery checkpoint')
                    return
                if 'slipped before reaching' not in str(error):
                    raise
                paper=self.recover(paper,remaining)
                self.dispose(paper,number)
            pending=remaining
            if number<3 and len(pending)!=3-number:
                raise Checkpoint('Track count changed after depositing a paper')
        self.record('complete',deposited=3)


if __name__=='__main__':
    with Context() as ctx:
        trial=ReconciledTrial(ctx)
        try:
            trial.run_all()
        except (Checkpoint,RuntimeError) as error:
            trial.record('needs_agent',reason=str(error))
        finally:
            trial.record('usage',**r03.baseline.single.vlm.usage())
            ctx.write_text('output/native-controller-report.json',json.dumps(trial.report,indent=2))
