"""Metrics with explicit validity; empty or missing masks never score as IoU=1."""
import numpy as np
import cv2

def mask_iou(real,sim):
    real=np.asarray(real,bool);sim=np.asarray(sim,bool)
    if real.shape!=sim.shape:raise ValueError("Mask shape mismatch")
    union=np.count_nonzero(real|sim)
    return float(np.count_nonzero(real&sim)/union) if union else None

def image_metrics(real,sim):
    if real.shape!=sim.shape or real.ndim!=3:raise ValueError("RGB shape mismatch")
    x=real.astype(np.float64)/255;y=sim.astype(np.float64)/255
    mse=float(np.mean((x-y)**2))
    ux=cv2.GaussianBlur(x,(11,11),1.5);uy=cv2.GaussianBlur(y,(11,11),1.5)
    vx=cv2.GaussianBlur(x*x,(11,11),1.5)-ux*ux
    vy=cv2.GaussianBlur(y*y,(11,11),1.5)-uy*uy
    cov=cv2.GaussianBlur(x*y,(11,11),1.5)-ux*uy
    ssim=((2*ux*uy+.01**2)*(2*cov+.03**2))/((ux*ux+uy*uy+.01**2)*(vx+vy+.03**2))
    return {"mse":mse,"psnr":min(100.,float(-10*np.log10(max(mse,1e-10)))),"ssim":float(np.mean(ssim[5:-5,5:-5]))}

def frame_loss(rgb_metrics,ious,confidence):
    valid=[(1-v,float(c)) for v,c in zip(ious,confidence) if v is not None and c>0]
    photo=.65*rgb_metrics["mse"]+.35*(1-rgb_metrics["ssim"])/2
    if not valid:return float(photo)
    mask=sum(x*w for x,w in valid)/sum(w for _,w in valid)
    return float(.7*mask+.3*photo)

def worst_windows(frame_scores,fps=30,seconds=1.,limit=10):
    scores=np.asarray(frame_scores,float)
    if scores.ndim!=1 or not np.isfinite(scores).all():raise ValueError("Invalid frame loss")
    n=min(len(scores),max(1,round(seconds*fps)))
    means=np.convolve(scores,np.ones(n)/n,mode="valid")
    candidates=np.argsort(-means,kind="stable");selected=[]
    for start in candidates:
        stop=int(start)+n
        if any(int(start)<x["stop"] and stop>x["start"] for x in selected):continue
        selected.append({"start":int(start),"stop":stop,"start_seconds":float(start/fps),
                         "stop_seconds":float(stop/fps),"mean_loss":float(means[start])})
        if len(selected)>=limit:break
    return selected

def regression_gate(baseline,candidate,policy):
    reasons=[]
    if baseline["protocol_hash"]!=candidate["protocol_hash"]:reasons.append("evaluation_protocol_changed")
    b={e["episode"]:e for e in baseline["episodes"]};c={e["episode"]:e for e in candidate["episodes"]}
    if set(b)!=set(c) or not b:reasons.append("episode_coverage_changed")
    for eid in b.keys()&c.keys():
        if b[eid]["frames"]!=c[eid]["frames"]:reasons.append(f"frame_coverage_changed:{eid}")
        if c[eid]["physics"].get("actuator_force_within_limits") is False:reasons.append(f"actuator_force_limit:{eid}")
        if c[eid]["physics"].get("max_contact_penetration_m",0)>max(b[eid]["physics"].get("max_contact_penetration_m",0),.002)+.002:reasons.append(f"penetration_regression:{eid}")
        if c[eid]["physics"]["warnings"]:reasons.append(f"physics_warnings:{eid}")
        if not c[eid]["physics"]["object_pose_reset_only"]:reasons.append(f"state_injection:{eid}")
        if c[eid]["mean_loss"]>b[eid]["mean_loss"]+policy["max_episode_regression"]:reasons.append(f"episode_regression:{eid}")
        if c[eid]["worst_window_loss"]>b[eid]["worst_window_loss"]+policy["max_worst_window_regression"]:reasons.append(f"worst_window_regression:{eid}")
        bm=np.array(b[eid]["mask_coverage"]);cm=np.array(c[eid]["mask_coverage"])
        if not np.array_equal(bm,cm):reasons.append(f"mask_coverage_changed:{eid}")
    improvement=baseline["mean_loss"]-candidate["mean_loss"]
    if not np.isfinite(improvement) or improvement<policy["minimum_improvement"]:reasons.append("insufficient_improvement")
    return {"accepted":not reasons,"reasons":reasons,"mean_loss_before":baseline["mean_loss"],
            "mean_loss_after":candidate["mean_loss"],"improvement":float(improvement)}
