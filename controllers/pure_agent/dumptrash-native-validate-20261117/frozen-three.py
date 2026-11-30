import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from api.runtime import Context

spec = importlib.util.spec_from_file_location('single_paper', Path('code/dumptrash/controller.py'))
single = importlib.util.module_from_spec(spec)
spec.loader.exec_module(single)


class ThreePaperTrial(single.Trial):
    def base_x(self, x):
        current = self.state['base']['pose_world']['position_m'][0]
        delta = float(x-current)
        if abs(delta) > .24:
            raise single.Checkpoint('Requested base displacement exceeds the approach bound')
        if abs(delta) > .003:
            self.ctx.value('arx_move_base', delta_xy_m=[delta, 0], frame='world', speed_m_s=.1)
            self.observe()
            if abs(self.state['base']['pose_world']['position_m'][0]-x) > .02:
                raise single.Checkpoint('Base missed the work stance')

    def surface(self, camera, pixel, upper=.955):
        u,v = pixel
        points = self.depth(camera, [(u+du,v+dv) for du,dv in ((0,0),(-3,0),(3,0),(0,-3),(0,3)) if 0<=u+du<320 and 0<=v+dv<240])
        paper = points[(points[:,2]>.838)&(points[:,2]<upper)]
        if len(paper)<3 or np.ptp(paper[:,2])>.025:
            raise single.Checkpoint(f'Paper landmark has inconsistent depth at {pixel}')
        return np.median(paper,axis=0)

    def inventory(self):
        points = self.point('front_rgb','Find exactly the three different crumpled white paper balls at the bottom of this view. The nearest left one is cut off by the frame, a second is behind it, and a third sits to the right. Choose interior surface points, one per ball. Exclude the flat printed sheet.',
            {'near': 'Interior of the nearest low-left paper, just above the bottom border', 'rear':'Interior of the paper behind the nearest paper', 'right':'Interior of the right-hand paper'})
        papers = [self.surface('front_rgb',points[key]) for key in ('near','rear','right')]
        if min(np.linalg.norm(a[:2]-b[:2]) for i,a in enumerate(papers) for b in papers[i+1:]) < .032:
            raise single.Checkpoint('Three papers did not localize as distinct surfaces')
        self.record('inventory', papers=[p.tolist() for p in papers])
        return papers

    def locate_pending(self, pending, camera):
        result = self.point(camera,'Locate every distinct crumpled paper ball still on the tabletop. Include any large partially cropped ball in the foreground between the jaws if visible. Return one interior point per ball. Ignore the flat printed page and any paper in the black bin.',
                            {'papers': ('distinct crumpled paper balls on the table, one interior point each',len(pending))})
        points = []
        for pixel in result['papers']:
            try:
                point = self.surface(camera,pixel)
            except single.Checkpoint:
                continue
            if not any(np.linalg.norm(point[:2]-old[:2])<.036 for old in points):
                points.append(point)
        if not points:
            raise single.Checkpoint('No pending tabletop papers were visible')
        return points

    def pickup(self, paper, offset, pitch):
        target = paper + np.array(offset)
        self.goal(target + np.array([0,0,.05]), pitch)
        self.goal(target)
        self.grip(0)
        self.move([0,0,.060])
        if self.gap < .040:
            return False
        try:
            held = np.median(self.depth('left_rgb', [[164,144],[152,134],[176,154]]),axis=0)
        except single.Checkpoint:
            return False
        return np.linalg.norm(held-self.wrist)<.20 and held[2]>paper[2]+.025

    def recover(self, target, other):
        for attempt in range(2):
            self.grip(1)
            candidates=[]
            for camera in ('left_rgb','front_rgb'):
                try:
                    candidates.extend(self.locate_pending([target,*other],camera))
                except single.Checkpoint:
                    continue
            ranked = sorted((p for p in candidates if np.linalg.norm(p[:2]-target[:2])<.22 and
                             all(np.linalg.norm(p[:2]-old[:2])>.035 for old in other)),
                            key=lambda p: np.linalg.norm(p[:2]-target[:2]))
            if not ranked:
                raise single.Checkpoint('Cannot distinguish the dropped paper from other pending papers')
            target = ranked[0]
            self.record('regrasp', attempt=attempt+1, point=target.tolist())
            if self.pickup(target,[-.005,-.098,.100-.006*attempt],0):
                return target
        raise single.Checkpoint('Grasp was lost after two regrasp attempts')

    def bin_count(self, count):
        result = self.point('left_rgb',f'Find up to {count} distinct crumpled white paper balls resting inside the black round floor bin. Return one interior point per visible paper ball. Do not count fingers, glossy rim, floor or flat areas. Return an empty list when empty.',
                            {'papers': ('interior pixel of each distinct visible paper in the bin',count)})
        verified=[]
        for pixel in result['papers']:
            try:
                p=self.depth('left_rgb',[pixel])[0]
            except single.Checkpoint:
                continue
            if np.linalg.norm(p[:2]-self.bin[:2])<.12 and .09<self.bin[2]-p[2]<.34 and all(np.linalg.norm(p-old)>.028 for old in verified):
                verified.append(p)
        self.record('bin_count', expected=count, observed=len(verified), surfaces=[p.tolist() for p in verified])
        return len(verified)

    def dispose(self, paper, number):
        held = np.median(self.depth('left_rgb',[[164,144],[152,134],[176,154]]),axis=0)
        if np.linalg.norm(held-self.wrist)>.20 or held[2]<paper[2]+.026:
            raise single.Checkpoint('Camera does not confirm a lifted paper')
        if abs(self.state['base']['pose_world']['position_m'][0]-self.carry_x)>.20:
            raise single.Checkpoint('Base stance too far from the bin for an arm-only carry')
        if self.gap<.042:
            raise single.Checkpoint('Paper lost while moving the base')
        held = np.median(self.depth('left_rgb',[[164,144],[152,134],[176,154]]),axis=0)
        target=self.wrist+np.r_[self.bin[:2]-held[:2],0.]
        self.goal(target)
        held = np.median(self.depth('left_rgb',[[164,144],[152,134],[176,154]]),axis=0)
        if self.gap < .040 or np.linalg.norm(held-self.wrist)>.20 or held[2]<paper[2]+.025:
            raise single.Checkpoint('Paper no longer observed in the jaws at the bin')
        self.grip(1)
        self.move([0,0,.045])
        if self.gap<.075 or self.bin_count(number)<number:
            raise single.Checkpoint('Could not confirm an additional paper in the bin')
        self.record('deposit', number=number)

    def run_all(self, right_first=False):
        if self.obs['simulation_step']!=0:
            raise single.Checkpoint('Three-paper controller requires a fresh reset')
        pending = self.inventory()
        self.move([.09,.015,.025],-.45)
        landmarks=self.point('left_rgb','Mark six points on the top edge of the round black floor bin opening to the left of the table. Spread around the rim and avoid the inner bottom and fingers.',
                             {'rim':('top rim points spread around the circle',6)})
        self.bin=self.circle('left_rgb',landmarks['rim'])
        self.carry_x=float(pending[0][0]+.15)
        self.base_x(self.carry_x)
        self.record('setup', bin=self.bin.tolist(), carry_x=self.carry_x)
        if right_first:
            pending = [pending[2], pending[0], pending[1]]
        self.run_pending(pending, 1, initial_pitch=-.42)

    def run_pending(self, pending, start, initial_pitch=0., held=False):
        for number in range(start,4):
            paper,*remaining=pending
            if number>start:
                # Bring the camera back over the remaining papers before choosing a descent.
                self.goal(np.r_[paper[:2]+[-.01,-.10],1.115])
                candidates=self.locate_pending(pending,'left_rgb')
                paper=min(candidates,key=lambda p:np.linalg.norm(p[:2]-paper[:2]))
                if remaining and min(np.linalg.norm(paper[:2]-old[:2]) for old in remaining)<.04:
                    raise single.Checkpoint('Pending paper association is ambiguous')
            if not (held and number==start):
                stance=float(np.clip(paper[0]+.15,self.carry_x-.025,self.carry_x+.085))
                self.base_x(stance)
                if not self.pickup(paper,[-.009,-.096,.112],initial_pitch if number==start else 0):
                    paper=self.recover(paper,remaining)
            self.dispose(paper,number)
            pending=remaining
        self.record('complete', deposited=3)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--right-first', action='store_true')
    args=parser.parse_args()
    with Context() as ctx:
        trial=ThreePaperTrial(ctx)
        try:
            if args.resume:
                d=json.loads(args.resume.read_text(encoding='utf-8-sig'))
                papers=np.asarray(d['papers'],dtype=float).reshape(-1,3)
                if (len(papers)!=4-d['start'] and not d.get('finish_only',False)) or not np.isfinite(papers).all():
                    raise single.Checkpoint('Resume inventory does not match the remaining count')
                if not trial.frame.startswith(d['instance']+':'):
                    raise single.Checkpoint('Resume coordinates refer to a different instance')
                trial.bin=np.asarray(d['bin'])
                trial.carry_x=d['carry_x']
                if d.get('finish_only',False):
                    trial.dispose(papers[0],d['start'])
                else:
                    trial.run_pending(list(papers), d['start'], held=d.get('held',False))
            else:
                trial.run_all(args.right_first)
        except (single.Checkpoint,RuntimeError) as exc:
            trial.record('needs_agent',reason=str(exc))
        finally:
            ctx.write_text(f'output/dumptrash-three-{trial.report[0]["frame"].split(":")[-1]}.json',json.dumps(trial.report,indent=2))
