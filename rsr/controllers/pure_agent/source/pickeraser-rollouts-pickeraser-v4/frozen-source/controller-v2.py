"""Pick the tray sponge using the right wrist, calibrated RGB-D and measured state."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import cv2
import numpy as np
from api.runtime import Context

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("vlm", ROOT/".agents/skills/gemini/scripts/vlm.py")
vlm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vlm)


class Checkpoint(Exception):
    pass


def matrix(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def rotvec(delta):
    v=np.array([delta[2,1]-delta[1,2],delta[0,2]-delta[2,0],delta[1,0]-delta[0,1]])/2
    length=np.linalg.norm(v)
    angle=math.atan2(length,np.clip((np.trace(delta)-1)/2,-1,1))
    return v*angle/max(length,1e-9)


class Pick:
    def __init__(self, ctx):
        self.ctx = ctx
        self.frames = []
        self.trace = []
        self.stage = "localize"

    def observe(self):
        response = self.ctx.call("arx_observe")
        self.obs = json.loads(response["content"][0]["text"])
        self.images = dict(zip(self.obs["rgb_cameras"],self.ctx.images(response),strict=True))
        self.frame = self.obs["frame_id"]
        self.frames.append(self.frame)
        state = self.obs["robot_state"]
        pose = state["eef"]["right"]["pose_world"]
        self.wrist = np.array(pose["position_m"])
        self.rotation = matrix(pose["quaternion_wxyz"])
        self.gap = state["grippers"]["right"]["joint_separation_m"]

    def record(self, **values):
        row = dict(stage=self.stage,frame=self.frame,**values)
        self.trace.append(row)
        print(json.dumps(row),flush=True)

    def depth(self, camera, pixels, radius=1):
        result = self.ctx.value("arx_pixel_to_position",camera=camera,
            frame_id=self.frame,pixels=np.asarray(pixels,dtype=int).tolist(),radius=radius,
            output_frame="world")
        points = [v["position_m"] for v in result["points"] if v["valid"]
                  and v["depth_spread_m"] is not None and v["depth_spread_m"] < .012]
        if len(points)<3:
            raise Checkpoint("Too few consistent observations for "+camera)
        return np.array(points)

    def locate_on_tray(self):
        description = {"eraser":"Center of the ochre/yellow front-facing sponge face on lower whiteboard tray, avoid white top",
                       "board":("Plain whiteboard enamel below any ink and above tray, points spread horizontally and at different heights, avoid sponge and board edge",6)}
        r=vlm.point(self.ctx,self.images["front_rgb"],"Locate the sponge face and plain enamel in this simulated whiteboard view.",description)
        if not r["ok"] or not r["px"]["eraser"]:
            raise Checkpoint("Sponge or whiteboard identity uncertain: "+str(r.get("why")))
        u,v=r["px"]["eraser"]
        h,s,value=cv2.split(cv2.cvtColor(vlm.load_image(self.images["front_rgb"]),cv2.COLOR_BGR2HSV))
        mask=((h>=10)&(h<=38)&(s>65)&(value>45)).astype("uint8")
        thickness=cv2.distanceTransform(mask,cv2.DIST_L2,5)
        ys,xs=np.nonzero(thickness>=2.5)
        distance=np.square(xs-u)+np.square(ys-v)
        plausible=np.flatnonzero(distance<34**2)
        if len(plausible)<7:
            raise Checkpoint("Semantic point disagrees with amber sponge appearance")
        nearest=plausible[np.argsort(distance[plausible])[:9]]
        targets=self.depth("front_rgb",np.c_[xs[nearest],ys[nearest]])
        center=np.median(targets,axis=0)
        board=self.depth("front_rgb",r["px"]["board"])
        _,_,vecs=np.linalg.svd(board-board.mean(0),full_matrices=False)
        normal=vecs[-1]
        if abs(normal[2])>.17 or np.max(abs((board-board.mean(0))@normal))>.012:
            raise Checkpoint("Local depth does not support a vertical whiteboard plane")
        normal[2]=0
        normal/=np.linalg.norm(normal)
        if (center-self.wrist)@normal < 0:
            normal=-normal
        face_to_board=float((board.mean(0)-center)@normal)
        if not .035 < face_to_board < .14:
            raise Checkpoint(f"Eraser face to panel spacing outside expected range: {face_to_board:.3f} m")
        self.record(face=center.tolist(),normal=normal.tolist(),panel_clearance_m=face_to_board,pixels=r["px"])
        return center,normal,face_to_board

    def held_candidate(self):
        im=vlm.load_image(self.images["right_rgb"])
        h,s,v=cv2.split(cv2.cvtColor(im,cv2.COLOR_BGR2HSV))
        mask=((h>=11)&(h<=38)&(s>65)&(v>45)).astype("uint8")
        mask[:70,:]=0
        mask[:, :25]=0
        mask[:, -25:]=0
        n,l,stats,centers=cv2.connectedComponentsWithStats(mask)
        eligible=[i for i in range(1,n) if stats[i,cv2.CC_STAT_AREA]>90 and
                  abs(centers[i,0]-im.shape[1]/2)<95]
        if not eligible:
            raise Checkpoint("No amber sponge visible between wrist fingers")
        i=max(eligible,key=lambda j:stats[j,cv2.CC_STAT_AREA])
        target=(l==i).astype("uint8")
        d=cv2.distanceTransform(target,cv2.DIST_L2,5)
        y,x=np.unravel_index(np.argsort(d.ravel())[-100::13],d.shape)
        points=self.depth("right_rgb",np.c_[x,y],1)
        value=np.median(points,axis=0)
        self.record(sponge=value.tolist(),midpoint=centers[i].tolist(),gap_m=self.gap)
        return value

    def move(self, goal, speed=.06, orientation=None, tolerance=.007):
        for _ in range(10):
            delta=np.array(goal)-self.wrist
            length=float(np.linalg.norm(delta))
            turn=rotvec(orientation@self.rotation.T) if orientation is not None else np.zeros(3)
            angle=np.linalg.norm(turn)
            if length<tolerance and angle<.078:
                return
            step=delta*min(1,.045/max(length,1e-9))
            rotation=turn*min(1,.21/max(angle,1e-9))
            before=self.wrist.copy()
            self.ctx.value("arx_move_eef",arm="right",frame="world",
                delta_xyz_m=step.tolist(),delta_rotvec_rad=rotation.tolist(),
                speed_m_s=speed,based_on_frame_id=self.frame)
            self.observe()
            error=float(np.linalg.norm(self.wrist-before-step))
            remaining=float(np.linalg.norm(self.wrist-goal))
            self.record(target=list(goal), translation_error_m=error, remaining_m=remaining)
            next_angle=np.linalg.norm(rotvec(orientation@self.rotation.T)) if orientation is not None else 0
            if remaining > .014 and (error>.045 or length-remaining < .003) and angle-next_angle<.03:
                raise Checkpoint("Measured wrist is no longer advancing toward the commanded goal")
        if np.linalg.norm(self.wrist-goal)>.014:
            raise Checkpoint("Wrist did not reach the bounded goal")

    def grip(self, opening):
        self.ctx.value("arx_gripper",arm="right",opening=opening,based_on_frame_id=self.frame)
        self.observe()

    def run(self, review_all=False):
        self.observe()
        face,forward,clearance=self.locate_on_tray()
        # Distal jaw midpoint measured in the initial RGB-D view, relative to wrist link.
        # This robot-specific transform follows measured wrist orientation.
        yaw=math.atan2(forward[1],forward[0])-math.atan2(.66011,.75117)
        heading=matrix([math.cos(yaw/2),0,0,math.sin(yaw/2)])
        lateral=np.cross([0,0,1],forward)
        # Wrist orientations are expressed relative to the panel. Replay contact
        # geometry motivates two alternatives for the extended tray.
        posture=np.array([-.022,.938,.295,-.182])
        early=np.array([-.035,.885,.462,-.053])
        late_posture=np.array([-.101,.876,.444,-.159])
        depth,across,height=.028,0.,.005
        outward_bias,late_clearance=np.zeros(3),.016
        pregrasp_offset=-.045*forward
        pregrasp_posture=None
        geometry="main tray"
        if clearance>.098:
            geometry="forward extension"
            posture=np.array([.0097,.9337,.3496,-.0772])
            early=np.array([-.0353,.9169,.3934,-.0568])
            late_posture=np.array([.0016,.9181,.3776,-.1201])
            depth,across,height=.029,-.014,.005
            outward_bias=.014*forward-.017*lateral
        elif clearance>.082 and (face-self.wrist)@lateral>.195:
            geometry="far-side extension"
            posture=np.array([.0413,.927,.3703,-.0416])
            early=np.array([.052,.9089,.4134,-.0154])
            late_posture=np.array([.0402,.9038,.4203,-.0694])
            depth,across,height=.025,.007,.018
            outward_bias=.022*forward-.023*lateral
            late_clearance=.025
            pregrasp_offset=-.038*forward-.038*lateral+np.array([0,0,.040])
            pregrasp_posture=np.array([.0556,.9186,.3844,-.0728])
        def aligned(q):
            return heading@matrix(q/np.linalg.norm(q))
        orientation=aligned(posture)
        tcp=orientation@np.array([.1534,-.0141,-.0054])
        desired=face + depth*forward + across*lateral - tcp + np.array([0,0,height])
        self.record(approach=geometry,grasp_target_m=desired.tolist())
        self.stage="pregrasp"
        if self.gap<.084:
            self.grip(1)
        pregrasp=desired+pregrasp_offset
        if (pregrasp-self.wrist)@forward>.070:
            # Starting from the parked reach, follow the demonstration's clear
            # arc before bringing the fingertips down beside the tray.
            displacement=pregrasp-self.wrist
            mid=self.wrist + .40*(displacement@forward)*forward + .40*(displacement@lateral)*lateral
            mid+=outward_bias+np.array([0,0,-.004])
            self.move(mid,orientation=aligned(early))
            late=self.wrist+.60*(pregrasp-self.wrist)
            late[2]=max(late[2],pregrasp[2]+late_clearance)
            self.move(late,orientation=aligned(late_posture))
        self.move(pregrasp,orientation=aligned(pregrasp_posture) if pregrasp_posture is not None else orientation)
        if review_all:
            raise Checkpoint("Review the approach before contact")
        self.stage="seat"
        before=self.held_candidate()
        if np.linalg.norm(before-face)>.065:
            raise Checkpoint("The wrist candidate disagrees with the tray localization")
        self.move(desired,speed=.035,orientation=orientation,
                  tolerance=.010 if geometry=="far-side extension" else .007)
        self.stage="close"
        difference=self.held_candidate()-before
        # A closer pitched view may switch from the exposed front face to
        # the upper surface. Tangential drift is the stronger displacement cue.
        if abs(difference@lateral)>.025 or abs(difference@forward)>.042 or abs(difference[2])>.035:
            raise Checkpoint("The eraser moved during approach")
        self.close_lift_retract(forward,geometry=="far-side extension")

    def close_lift_retract(self, forward, far_side=False):
        self.stage="close"
        self.grip(0)
        closed=self.held_candidate()
        if not .035<self.gap<.084:
            raise Checkpoint("The fingers did not close onto a sponge-sized object")
        self.stage="lift"
        wrist_start=self.wrist.copy()
        closed_in_wrist=self.rotation.T@(closed-wrist_start)
        closed_gap=self.gap
        lift_delta=np.array([0.,0.,.045])
        if far_side:
            # Lead the rise toward the exposed side of the tray. This keeps
            # the forearm clear before the longer withdrawal.
            lift_delta-=.021*np.cross([0,0,1],forward)
        self.move(wrist_start+lift_delta,speed=.045)
        lifted=self.held_candidate()
        lifted_in_wrist=self.rotation.T@(lifted-self.wrist)
        # Compare visible surface and retained width together. Elastic compression
        # and camera viewpoint can move the measured patch within the sponge.
        if (lifted[2]-closed[2]<.027 or np.linalg.norm(lifted_in_wrist-closed_in_wrist)>.041
                or self.gap<.035 or abs(self.gap-closed_gap)>.012):
            raise Checkpoint("The eraser did not reliably follow the lift")
        final=self.retract(forward,lifted)
        self.record(status="completion_claim",lift_m=float(final[2]-closed[2]),
                    retraction_m=float((lifted-final)@forward))

    def retract(self, forward, lifted):
        self.stage="retract"
        prior=self.wrist.copy()
        prior_in_wrist=self.rotation.T@(lifted-prior)
        lateral=np.cross([0,0,1],forward)
        yaw=math.atan2(forward[1],forward[0])-math.atan2(.66011,.75117)
        heading=matrix([math.cos(yaw/2),0,0,math.sin(yaw/2)])
        posture=np.array([.043,.938,.316,-.136])
        orientation=heading@matrix(posture/np.linalg.norm(posture))
        self.move(prior-.10*forward-.09*lateral+np.array([0,0,.022]),speed=.06,orientation=orientation)
        # An on-demand observation alone does not advance physics. A stationary
        # EEF hold lets the loaded grasp settle before the terminal check.
        self.ctx.value("arx_move_eef",arm="right",frame="world",delta_xyz_m=[0.,0.,0.],
                       speed_m_s=.03,based_on_frame_id=self.frame)
        self.observe()
        final=self.held_candidate()
        final_in_wrist=self.rotation.T@(final-self.wrist)
        if np.linalg.norm(final_in_wrist-prior_in_wrist)>.036 or self.gap<.03:
            raise Checkpoint("The eraser did not remain in hand during retraction")
        self.record(retraction_m=float((lifted-final)@forward))
        return final


def main(ctx, review_all=False, seated_forward=None, retract_forward=None):
    trial=Pick(ctx)
    status="completion_claim"
    reason="Observation checks passed"
    try:
        if retract_forward is not None:
            trial.observe()
            direction=np.array([*retract_forward,0.0])
            if not .035<trial.gap<.084:
                raise Checkpoint("Retraction resume requires a held sponge")
            trial.retract(direction/np.linalg.norm(direction),trial.held_candidate())
        elif seated_forward is None:
            trial.run(review_all)
        else:
            trial.observe()
            trial.held_candidate()
            if trial.gap < .084:
                raise Checkpoint("Seated recovery requires open jaws")
            direction=np.array([*seated_forward,0.0])
            trial.close_lift_retract(direction/np.linalg.norm(direction))
    except (Checkpoint,RuntimeError) as exc:
        status,reason="needs_agent",str(exc)
    result=dict(status=status,reason=reason,stage=trial.stage,frames=trial.frames,trace=trial.trace,gemini=vlm.usage())
    print(json.dumps(result),flush=True)
    ctx.write_text("output/pick-eraser-controller-report.json",json.dumps(result,indent=2))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--review-all",action="store_true")
    parser.add_argument("--resume-seated-forward",type=float,nargs=2)
    parser.add_argument("--resume-retract-forward",type=float,nargs=2)
    args=parser.parse_args()
    with Context() as context:
        main(context,args.review_all,args.resume_seated_forward,args.resume_retract_forward)
