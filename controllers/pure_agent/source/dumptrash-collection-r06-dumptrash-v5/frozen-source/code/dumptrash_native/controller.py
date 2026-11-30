import importlib.util
import json
from pathlib import Path

import numpy as np
from api.runtime import Context

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('baseline', ROOT / 'code/dumptrash_three/controller.py')
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)
Checkpoint = baseline.single.Checkpoint


class NativeTrial(baseline.ThreePaperTrial):
    def base_x(self, x):
        # Bound each move; some native resets require a longer lateral approach.
        for _ in range(3):
            current = self.state['base']['pose_world']['position_m'][0]
            if abs(x-current) < .007:
                return
            super().base_x(current + float(np.clip(x-current,-.20,.20)))
        if abs(self.state['base']['pose_world']['position_m'][0]-x) >= .013:
            raise Checkpoint('Could not reach measured pickup stance in bounded segments')

    def survey(self, expected, cameras, seeds=()):
        positions = list(seeds)
        for camera in cameras:
            try:
                seen = self.locate_pending([None] * expected, camera)
            except Checkpoint:
                continue
            for paper in seen:
                if all(np.linalg.norm(paper[:2]-p[:2]) > .039 for p in positions):
                    positions.append(paper)
            if len(positions) == expected:
                return positions
        return positions

    def inventory(self):
        papers = self.survey(3, ('front_rgb', 'right_rgb', 'left_rgb'))
        if len(papers) < 3:
            # A backward stance shows paper previously clipped by the head image border.
            self.ctx.value('arx_move_base', delta_xy_m=[0,-.12],frame='world',speed_m_s=.08)
            self.observe()
            try:
                papers = super().inventory()
            except Checkpoint:
                papers = self.survey(3, ('front_rgb','right_rgb','left_rgb'),papers)
            self.ctx.value('arx_move_base',delta_xy_m=[0,.12],frame='world',speed_m_s=.08)
            self.observe()
        if len(papers)!=3:
            raise Checkpoint(f'Expected three distinct papers, localized {len(papers)}')
        papers.sort(key=lambda point: point[1])
        self.record('inventory',papers=[p.tolist() for p in papers])
        return papers

    def dispose(self, paper, number):
        held = self.held_point(paper)
        target = self.wrist + np.r_[self.bin[:2] - held[:2],0.]
        for _ in range(8):
            if np.linalg.norm(target-self.wrist) <= .010:
                break
            delta = target - self.wrist
            if np.linalg.norm(delta) > .105:
                delta *= .105 / np.linalg.norm(delta)
            try:
                self.move(delta)
            except RuntimeError as error:
                if 'IK did not converge' not in str(error):
                    raise
                self.observe()
                self.held_point(paper)
                lateral = float(np.clip(delta[0],-.07,.07))
                self.ctx.value('arx_move_base',delta_xy_m=[lateral,0],frame='world',speed_m_s=.035)
                self.observe()
            if self.gap < .040:
                self.record('carry_slip', wrist=self.wrist.tolist())
                self.grip(1)
                # A fall at the rim can already have deposited the paper.
                if np.linalg.norm(self.wrist[:2]-target[:2]) < .17:
                    self.goal(target + np.array([0,0,.045]))
                    if self.bin_count(number) >= number:
                        self.record('deposit', number=number, early_release=True)
                        return
                raise Checkpoint('Paper slipped before reaching the bin')
        else:
            raise Checkpoint('Carry target remained out of reach')
        self.held_point(paper)
        self.grip(1)
        self.move([0,0,.045])
        if self.gap < .075:
            raise Checkpoint('Left gripper did not reopen')
        if self.bin_count(number) < number:
            # A paper jammed at maximum jaw travel can clear when its support angle changes.
            for pitch in (.35,-.58,.23):
                try:
                    still_held = self.held_point(paper)
                except Checkpoint:
                    still_held = None
                if still_held is not None:
                    delta = self.bin[:2] - still_held[:2]
                    if np.linalg.norm(delta) > .12:
                        raise Checkpoint('Wedged paper has moved outside the release corridor')
                    self.move(np.r_[delta,0.],pitch)
                else:
                    self.move([-.025,0,.025],pitch)
                if self.bin_count(number) >= number:
                    self.record('release_recovery',number=number)
                    break
            else:
                raise Checkpoint('Could not confirm the expected paper count after release recovery')
        self.record('deposit',number=number)

    def held_point(self, paper):
        if self.gap < .040:
            raise Checkpoint('Measured jaws lost contact')
        held = np.median(self.depth('left_rgb', [[164,144],[152,134],[176,154]]), axis=0)
        if np.linalg.norm(held-self.wrist)>.20 or held[2]<paper[2]+.025:
            raise Checkpoint('Held surface not visible above the table')
        return held

    def run_pending(self, pending, start, initial_pitch=0., held=False):
        for number in range(start,4):
            paper,*remaining=pending
            if number>start:
                self.goal(np.r_[paper[:2]+[-.01,-.10],1.115])
                candidates=self.survey(len(pending), ('left_rgb','front_rgb','right_rgb'))
                if len(candidates)==len(pending):
                    # Choose the clearest available grasp and refresh every saved location.
                    paper = min(candidates,key=lambda p: np.linalg.norm(p[:2]-self.wrist[:2]))
                    remaining = [p for p in candidates if p is not paper]
                elif candidates:
                    paper=min(candidates,key=lambda p:np.linalg.norm(p[:2]-paper[:2]))
                    if remaining and min(np.linalg.norm(paper[:2]-p[:2]) for p in remaining)<.033:
                        raise Checkpoint('Pending paper association ambiguous')
            stance=float(np.clip(paper[0]+.15,self.carry_x-.045,self.carry_x+.085))
            self.base_x(stance)
            if not self.pickup(paper,[-.009,-.096,.108],initial_pitch if number==start else 0):
                paper=self.recover(paper,remaining)
            try:
                self.dispose(paper,number)
            except Checkpoint as error:
                if 'slipped before reaching' not in str(error):
                    raise
                paper=self.recover(paper,remaining)
                self.dispose(paper,number)
            pending=remaining
        self.record('complete',deposited=3)


if __name__=='__main__':
    with Context() as ctx:
        trial=NativeTrial(ctx)
        try:
            trial.run_all()
        except (Checkpoint,RuntimeError) as error:
            trial.record('needs_agent',reason=str(error))
        finally:
            trial.record('usage',**baseline.single.vlm.usage())
            ctx.write_text('output/native-controller-report.json',json.dumps(trial.report,indent=2))
