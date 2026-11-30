"""Wipe dark ink on an observed board with the right-hand held sponge."""
import base64
from io import BytesIO
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from api.runtime import Context

FACE = Rotation.from_quat([-.11, .015, .66, .74], scalar_first=True).as_matrix()


class Wipe:
    def __init__(self, ctx):
        self.ctx = ctx
        self.observe()
        self.rest = self.pos.copy(), self.rot
        self.center, self.basis = self.fit_board()
        self.orientation = Rotation.from_matrix(self.basis @ FACE)
        self.standoff, self.foot_bias = self.measure_tool()
        self.points = self.mark_points()
        if len(self.points) < 5:
            raise RuntimeError("No reliable ink on the observed board")
        self.box = np.quantile(self.points, [.005, .995], axis=0)
        self.initial_mark_count = len(self.points)
        self.log('localization', board_pos=self.center.tolist(), basis=self.basis.tolist(),
                 bounds=self.box.tolist(), points=len(self.points), face_reach_m=self.standoff,
                 tangent_bias_m=self.foot_bias.tolist(), clearance_m=self.board(self.pos)[0])

    def log(self, event, **values):
        print(json.dumps(dict(event=event, frame=self.frame, **values)), flush=True)

    def observe(self):
        reply = self.ctx.call('arx_observe')
        obs = json.loads(next(b['text'] for b in reply['content'] if b['type'] == 'text'))
        self.frame = obs['frame_id']
        state = obs['robot_state']
        wrist = state['eef']['right']['pose_world']
        self.pos = np.asarray(wrist['position_m'])
        self.rot = Rotation.from_quat(wrist['quaternion_wxyz'], scalar_first=True)
        self.gap = state['grippers']['right']['joint_separation_m']
        if not .045 < self.gap < .085:
            raise RuntimeError(f"Measured held-sponge gripper separation invalid: {self.gap:.4f} m")
        self.images = dict(zip(obs['rgb_cameras'],self.ctx.images(reply)))

    def rgb(self, camera):
        block = self.images[camera]
        return np.asarray(Image.open(BytesIO(base64.b64decode(block['data']))).convert("RGB"))

    def depth(self, pixels, camera):
        args = [[int(u), int(v)] for u,v in pixels]
        result = []
        for i in range(0, len(args), 12):
            result += self.ctx.value('arx_pixel_to_position', frame_id=self.frame,
                                     camera=camera, pixels=args[i:i+12], radius=1,
                                     output_frame='world')['points']
        return np.asarray([p['position_m'] for p in result if p['valid'] and p['depth_spread_m'] < .009])

    def fit_board(self):
        image = self.rgb('front_rgb')
        h,w = image.shape[:2]
        grid = [(x,y) for x in range(28,w-16,23) for y in range(23,h-13,25)]
        good = [(x,y) for x,y in grid if np.ptp(image[y,x].astype(float)) < 27 and np.mean(image[y,x]) > 112]
        pts = self.depth(good,'front_rgb')
        if len(pts) < 18:
            raise RuntimeError("Insufficient front-camera panel depth")
        rng = np.random.default_rng(63)
        best = []
        for _ in range(144):
            a,b,c = pts[rng.choice(len(pts),3,replace=False)]
            n = np.cross(b-a,c-a)
            norm = np.linalg.norm(n)
            if norm < 1e-6 or abs(n[2])/norm > .24:
                continue
            hit = np.abs((pts-a)@n/norm) < .004
            if np.count_nonzero(hit) > len(best):
                best = pts[hit]
        if len(best) < 15:
            raise RuntimeError("Could not isolate the board plane")
        center = np.mean(best,axis=0)
        _,_,vv = np.linalg.svd(best-center)
        n = vv[-1]
        n *= np.sign(np.dot(n,self.pos-center))
        up = np.array([0.,0.,1.])
        up -= np.dot(n,up)*n
        up /= np.linalg.norm(up)
        return center, np.column_stack((n,np.cross(up,n),up))

    def board(self, points):
        return (points-self.center) @ self.basis

    def measure_tool(self):
        im = self.rgb('right_rgb')
        hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
        yellow = (hsv[:,:,0]>9)&(hsv[:,:,0]<34)&(hsv[:,:,1]>96)&(hsv[:,:,2]>58)
        y,x = np.nonzero(yellow)
        if len(x) < 400:
            raise RuntimeError("Could not confirm the held sponge in wrist RGB")
        candidates = np.c_[x,y][::max(1,len(x)//145)]
        p = self.depth(candidates,'right_rgb')
        local = self.rot.inv().apply(p-self.pos)
        local = local[(local[:,0]>.07)&(local[:,0]<.24)&(np.max(abs(local[:,1:]),axis=1)<.082)]
        if len(local)<20:
            raise RuntimeError("Could not measure held-sponge geometry")
        offsets = self.orientation.apply(local) @ self.basis
        normal = np.quantile(-offsets[:,0],.95)
        bias = np.clip(np.median(offsets[:,1:],axis=0),-.023,.023)
        self.log('tool_geometry', observed_reach_m=float(normal), samples=len(local))
        return float(np.clip(normal+.018,.178,.194)), bias*.42

    def mark_points(self, box=None):
        image = self.rgb('front_rgb')
        gray = cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
        # Thin dark local features: a thick shadow or dark wrist is rejected by
        # local contrast/color and board-depth gating.
        background = cv2.GaussianBlur(gray,(13,13),3).astype(np.int16)
        low = (gray<112)&(background-gray.astype(np.int16)>29)&(np.ptp(image,axis=2)<30)
        h,w=gray.shape
        low[:int(.04*h)]=False
        low[int(.83*h):]=False
        low[:,:int(.10*w)]=False
        low[:,int(.97*w):]=False
        n, labels, stats, _ = cv2.connectedComponentsWithStats(low.astype(np.uint8))
        candidates = []
        for k in range(1,n):
            x,y,w,h,area = stats[k]
            if area < 3:
                continue
            yy,xx = np.nonzero(labels==k)
            sel = np.linspace(0,area-1,min(area,max(4,area//3)),dtype=int)
            candidates.extend(np.c_[xx[sel],yy[sel]].tolist())
        if not candidates:
            return np.empty((0,2))
        candidates = np.asarray(candidates)
        if len(candidates)>210:
            candidates = candidates[np.linspace(0,len(candidates)-1,210,dtype=int)]
        # Plane gating rejects non-board structures and allows long connected
        # writing to remain in the observation regardless of pixel span.
        p = self.depth(candidates,'front_rgb')
        if not len(p):
            return np.empty((0,2))
        p = self.board(p)
        inside = abs(p[:,0]) < .0045
        if box is not None:
            inside &= np.all((p[:,1:]>=box[0]-.017)&(p[:,1:]<=box[1]+.017),axis=1)
        return p[inside,1:]

    def move(self, target, rot, speed=.05, strict=True):
        for _ in range(5):
            dw = target-self.pos
            dr = (rot*self.rot.inv()).as_rotvec()
            if np.linalg.norm(dw) < .004 and np.linalg.norm(dr) < .06:
                return True
            scale = max(1., np.linalg.norm(dw)/.105, np.linalg.norm(dr)/.50)
            for retry in (1.,1.8):
                try:
                    self.ctx.value('arx_move_eef',arm='right',delta_xyz_m=(dw/(scale*retry)).tolist(),
                                   delta_rotvec_rad=(dr/(scale*retry)).tolist(),based_on_frame_id=self.frame,
                                   frame='world',speed_m_s=speed)
                    break
                except RuntimeError as exc:
                    if strict and retry == 1.8:
                        raise
                    if retry == 1.8:
                        self.log('limited_motion', error=str(exc))
                        return False
            self.observe()
        error = float(np.linalg.norm(target-self.pos))
        self.log('tracking_residual', error_m=error, target=self.board(target).tolist(), gap_m=self.gap)
        if strict and error > .027:
            raise RuntimeError(f'Board-relative waypoint tracking error {error:.3f} m')
        return error <= .025

    def goto(self, board_point, speed=.05, strict=True):
        return self.move(self.center+self.basis @ board_point,self.orientation,speed,strict)

    @staticmethod
    def groups(points):
        if not len(points):
            return []
        d=np.linalg.norm(points[:,None,:]-points[None,:,:],axis=2)
        seen = set()
        groups = []
        for i in range(len(points)):
            if i in seen:
                continue
            found=[i]; seen.add(i)
            for j in found:
                for k in np.flatnonzero(d[j]<.032):
                    if k not in seen:
                        found.append(k); seen.add(k)
            if len(found)>=4:
                groups.append(points[found])
        return groups

    @staticmethod
    def coverage_groups(points):
        """Fit bounded local sweeps to a wide cluster in observed board metres."""
        low, high = np.quantile(points, [.02, .98], axis=0)
        if max(high-low) <= .155:
            return [points]
        center = np.mean(points, axis=0)
        _, _, axes = np.linalg.svd(points-center, full_matrices=False)
        along = (points-center) @ axes[0]
        ordered = points[np.argsort(along)]
        halves = np.array_split(ordered, 2)
        return [patch for half in halves for patch in Wipe.coverage_groups(half)]

    def clear_board(self, target=.242):
        current=self.board(self.pos)
        if current[0]>=target-.008:
            return True
        current[0]=target
        xyz=self.center+self.basis@current
        self.move(xyz,self.rot,.048,False)
        if self.board(self.pos)[0]>target-.014:
            return True
        # Recover joint range by applying a bounded amount of the rest wrist
        # orientation with retreat. No regrasp or non-observational input.
        relative=(self.rest[1]*self.rot.inv()).as_rotvec()
        angle=np.linalg.norm(relative)
        for factor in (.12,.24,.36):
            rot=Rotation.from_rotvec(relative*factor) * self.rot
            self.move(xyz,rot,.048,False)
            if self.board(self.pos)[0]>target-.014:
                return True
        return False

    def wipe_cluster(self, points, x, offset=0.):
        lo,hi=np.quantile(points,[.02,.98],axis=0)
        axis=int(np.argmax(hi-lo))
        if hi[axis]-lo[axis]<.03:
            axis=1
        lateral=1-axis
        start=(lo+hi)/2-self.foot_bias
        finish=start.copy()
        start[axis]=hi[axis]-.007-self.foot_bias[axis]
        finish[axis]=lo[axis]+.006-self.foot_bias[axis]
        if abs(start[axis]-finish[axis])<.033:
            mid=(start[axis]+finish[axis])/2
            start[axis],finish[axis]=mid+.021,mid-.021
        start[lateral]+=offset
        finish[lateral]+=offset
        if np.linalg.norm(finish-self.board(self.pos)[1:])<np.linalg.norm(start-self.board(self.pos)[1:]):
            start,finish=finish,start
        self.log('stroke',normal_m=float(x),from_yz=start.tolist(),to_yz=finish.tolist())
        if not self.clear_board(.221):
            return False
        if not self.goto(np.r_[max(.229,x+.043),start],.052,False):
            return False
        if not self.goto(np.r_[x+.010,start],.039,False):
            self.clear_board()
            return False
        self.goto(np.r_[x,start],.033,False)
        self.goto(np.r_[x,finish],.034,False)
        return self.clear_board()

    def retreat(self):
        self.clear_board()
        p=self.board(self.pos)
        if p[0]>=.230:
            self.move(self.rest[0],self.rest[1],.058,False)
        self.clear_board()
        p=self.board(self.pos)
        self.log('withdrawn',board_wrist_m=p.tolist(),gap_m=self.gap)
        return p[0]>.228

    def run(self):
        remaining=self.points
        x=self.standoff
        for attempt in range(3):
            groups = [patch for group in self.groups(remaining)
                      for patch in self.coverage_groups(group)]
            if not groups:
                break
            groups.sort(key=lambda g: np.linalg.norm(g.mean(axis=0)-self.board(self.pos)[1:]))
            for g in groups[:6]:
                self.wipe_cluster(g,x,.0 if attempt==0 else (-.009 if attempt==1 else .008))
            self.retreat()
            remaining=self.mark_points(self.box)
            self.log('inspect_remaining',pass_number=attempt+1,samples=len(remaining),
                     initial_samples=self.initial_mark_count,normal_m=x)
            if len(remaining) < max(4,.12*self.initial_mark_count):
                break
            x=max(.168,x-.006)
        if not self.retreat():
            raise RuntimeError("Could not establish adequate board-normal withdrawal")
        return dict(status='observed_sequence_complete', frame=self.frame,
                    remaining_depth_verified_samples=len(remaining),initial_samples=self.initial_mark_count,
                    wrist_board_coordinates_m=self.board(self.pos).tolist(),
                    measured_gripper_separation_m=self.gap)


if __name__ == '__main__':
    with Context() as ctx:
        try:
            report=Wipe(ctx).run()
        except (RuntimeError,ValueError) as exc:
            report=dict(status='needs_agent',why=str(exc))
        print(json.dumps(report),flush=True)
        Path('output').mkdir(exist_ok=True)
        Path('output/controller-report.json').write_text(json.dumps(report,indent=2)+'\n')
