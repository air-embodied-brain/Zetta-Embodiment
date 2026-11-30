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
        return float(np.clip(normal+.009,.174,.194)), bias

    def mark_points(self, box=None):
        image = self.rgb('front_rgb')
        gray = cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
        # Thin dark local features: a thick shadow or dark wrist is rejected by
        # local contrast/color and board-depth gating.
        background = cv2.GaussianBlur(gray,(13,13),3).astype(np.int16)
        low = (gray<134)&(background-gray.astype(np.int16)>29)&(np.ptp(image,axis=2)<30)
        low[:7]=False; low[-7:]=False; low[:,:7]=False; low[:,-7:]=False
        n, labels, stats, _ = cv2.connectedComponentsWithStats(low.astype(np.uint8))
        candidates = []
        for k in range(1,n):
            x,y,w,h,area = stats[k]
            if area < 3 or w > 150 or h > 140:
                continue
            yy,xx = np.nonzero(labels==k)
            sel = np.linspace(0,area-1,min(area,max(4,area//3)),dtype=int)
            candidates.extend(np.c_[xx[sel],yy[sel]].tolist())
        if not candidates:
            return np.empty((0,2))
        candidates = np.asarray(candidates)
        if len(candidates)>210:
            candidates = candidates[np.linspace(0,len(candidates)-1,210,dtype=int)]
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

    def wipe_lane(self, y, start, end, x):
        self.log('lane',normal_m=float(x),start_yz=[float(y),float(start)],end_yz=[float(y),float(end)])
        self.goto(np.array([max(.228,x+.04),y,start]))
        self.goto(np.array([x+.013,y,start]))
        self.goto(np.array([x,y,start]),.035)
        self.goto(np.array([x,y,end]),.033,False)
        current = self.board(self.pos)
        current[0] = max(.238,x+.052)
        self.goto(current,.047,False)

    def lanes(self, points, spacing=.046):
        low,high=np.quantile(points[:,0],[0,.999])
        count=min(7,max(1,int(np.ceil((high-low)/spacing))))
        boundaries=np.linspace(low-.0001,high+.0001,count+1)
        route=[]
        for a,b in zip(boundaries[:-1],boundaries[1:]):
            p=points[(points[:,0]>=a)&(points[:,0]<b)]
            if len(p) < 2:
                continue
            lo,hi=np.quantile(p[:,1],[0,1])
            y=np.median(p[:,0])-self.foot_bias[0]
            route.append((y,hi+.014-self.foot_bias[1],lo-.014-self.foot_bias[1]))
        # First lane closest to the supported rest pose; keep the route coherent.
        if route and abs(route[-1][0]-self.board(self.pos)[1])<abs(route[0][0]-self.board(self.pos)[1]):
            route.reverse()
        return route

    def retreat(self):
        p=self.board(self.pos)
        if p[0] < .235:
            p[0]=.243
            self.goto(p,.05,False)
        p=self.board(self.pos)
        self.move(self.rest[0],self.rest[1],.057,False)
        if self.board(self.pos)[0] < .226:
            p=self.board(self.pos);p[0]=.24
            self.goto(p,.05,False)
        self.log('withdrawn',board_wrist_m=self.board(self.pos).tolist(),gap_m=self.gap)

    def run(self):
        center=self.box.mean(axis=0)-self.foot_bias
        # Rotate and translate at well clear standoff.
        self.goto(np.r_[max(.275,self.standoff+.09),center],.048)
        remaining=self.points
        x=self.standoff
        for attempt in range(3):
            route=self.lanes(remaining,.044 if attempt==0 else .036)
            if not route:
                break
            for i,(y,z1,z2) in enumerate(route):
                if (i+attempt)%2:
                    z1,z2=z2,z1
                self.wipe_lane(y,z1,z2,x)
            self.retreat()
            remaining=self.mark_points(self.box)
            self.log('inspect_remaining',pass_number=attempt+1,samples=len(remaining),
                     initial_samples=self.initial_mark_count,normal_m=x)
            if len(remaining) < max(4,.11*self.initial_mark_count):
                break
            x=max(.166,x-.006)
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
