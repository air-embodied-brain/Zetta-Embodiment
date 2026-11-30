"""Render synchronized real/cloud review videos without invented geometry."""
import argparse, json, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/".runtime/reconstruction_deps"))
import cv2
import imageio_ffmpeg
import numpy as np

def project(points, colors, k, c2w, hw):
    h,w=hw
    inv=np.linalg.inv(c2w)
    xyz=points@inv[:3,:3].T+inv[:3,3]
    valid=np.isfinite(xyz).all(1)&(xyz[:,2]>1e-6)
    xyz,colors=xyz[valid],colors[valid]
    uvw=xyz@k.T
    uv=np.rint(uvw[:,:2]/uvw[:,2:]).astype(np.int64)
    valid=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
    uv,z,colors=uv[valid],xyz[valid,2],colors[valid]
    # Exact nearest-depth winner per pixel; no inpainting or surface completion.
    ids=uv[:,1]*w+uv[:,0]
    order=np.lexsort((z,ids))
    sorted_ids=ids[order]
    take=np.r_[True,sorted_ids[1:]!=sorted_ids[:-1]]
    indices=order[take]
    out=np.full((h*w,3),18,dtype=np.uint8)
    out[ids[indices]]=colors[indices]
    return out.reshape(h,w,3)

def camera_at(eye,target):
    forward=target-eye; forward/=np.linalg.norm(forward)
    right=np.cross(np.array([0.,1.,0.]),forward); right/=np.linalg.norm(right)
    down=np.cross(forward,right)
    out=np.eye(4); out[:3,:3]=np.column_stack((right,down,forward));out[:3,3]=eye
    return out

def tile(image,label,size=(480,360)):
    h,w=image.shape[:2]; tw,th=size
    scale=min(tw/w,th/h)
    resized=cv2.resize(image,(max(1,round(w*scale)),max(1,round(h*scale))))
    box=np.full((th+30,tw,3),25,np.uint8)
    y=30+(th-resized.shape[0])//2;x=(tw-resized.shape[1])//2
    box[y:y+resized.shape[0],x:x+resized.shape[1]]=resized
    cv2.putText(box,label,(9,21),cv2.FONT_HERSHEY_SIMPLEX,.50,(235,240,244),1,cv2.LINE_AA)
    return box

def crop(im):
    h,w=im.shape[:2]
    return im[0:round(.64*h),round(.30*w):round(.78*w)]

def save_ply(path,points,colors,max_points=350000):
    valid=np.isfinite(points).all(1)
    points,colors=points[valid],colors[valid]
    if len(points)>max_points:
        ids=np.linspace(0,len(points)-1,max_points,dtype=int)
        points,colors=points[ids],colors[ids]
    dtype=np.dtype([("x","<f4"),("y","<f4"),("z","<f4"),("red","u1"),("green","u1"),("blue","u1")])
    vertices=np.empty(len(points),dtype=dtype)
    for i,key in enumerate(["x","y","z"]):vertices[key]=points[:,i]
    for i,key in enumerate(["red","green","blue"]):vertices[key]=colors[:,i]
    header=f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    with path.open("wb") as f:f.write(header.encode()); f.write(vertices.tobytes())

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--predictions",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--model",required=True)
    p.add_argument("--episodes",nargs="+",type=int)
    p.add_argument("--confidence-percentile",type=float,default=0)
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((a.inputs/"manifest.json").read_text())
    report={"model":a.model,"confidence_percentile":a.confidence_percentile,
            "display":"All finite points; z-buffer projection; no inpainting, temporal smoothing or framewise scale alignment",
            "point_color":"Input RGB attached to the corresponding predicted 3D point",
            "orbit_camera":"Fixed per episode from the first prediction; +18 degree azimuth around initial rack",
            "episodes":[]}
    saved_report=a.output/f"{a.model}_render_report.json"
    if saved_report.exists():
        previous=json.loads(saved_report.read_text())
        if previous.get("confidence_percentile") == a.confidence_percentile:
            report["episodes"]=previous["episodes"]
    for ep in manifest["episodes"]:
        eid=ep["episode_id"]
        if a.episodes and eid not in a.episodes:continue
        frames=ep["frame_indices"]
        base=a.predictions/f"episode_{eid:06d}"
        if not all((base/f"{f:06d}.npz").exists() for f in frames):
            raise RuntimeError(f"Incomplete predictions for episode {eid}; do not fabricate missing frames")
        first=np.load(base/f"{frames[0]:06d}.npz")
        cloud0, rgb0=first["points"],first["colors"]
        hsv=cv2.cvtColor(rgb0[0],cv2.COLOR_RGB2HSV)
        yellow=(hsv[...,0]>18)&(hsv[...,0]<40)&(hsv[...,1]>100)&(hsv[...,2]>70)
        good=yellow&np.isfinite(cloud0[0]).all(-1)
        target=np.median(cloud0[0][good],axis=0) if good.sum()>10 else np.nanmedian(cloud0[0].reshape(-1,3),axis=0)
        angle=np.deg2rad(18)
        rot=np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]])
        eye=target+rot@(-target)
        oblique=camera_at(eye,target)
        h0,w0=rgb0.shape[1:3]
        k_novel=first["intrinsics"][0].copy()
        # Put the initial rack center at the center of the novel-view tile.
        k_novel[0,2]=w0/2;k_novel[1,2]=h0/2
        k_novel[:2,:2]*=1.7
        outfile=a.output/f"{a.model}_episode_{eid:06d}_real_cloud.mp4"
        ff=imageio_ffmpeg.get_ffmpeg_exe()
        command=[ff,"-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s","1440x1170",
                 "-r",str(manifest["playback_fps"]),"-i","-","-an","-c:v","libx264",
                 "-preset","fast","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(outfile)]
        writer=subprocess.Popen(command,stdin=subprocess.PIPE)
        qa=[]
        try:
            for count,frame in enumerate(frames):
                z=np.load(base/f"{frame:06d}.npz")
                points=z["points"].reshape(-1,3);colors=z["colors"].reshape(-1,3)
                conf=z["confidence"].reshape(-1)
                valid=np.isfinite(points).all(1)&np.isfinite(conf)
                if a.confidence_percentile>0:
                    valid &= conf>=np.percentile(conf[valid],a.confidence_percentile)
                points,colors=points[valid],colors[valid]
                reals=[cv2.cvtColor(cv2.imread(str(a.inputs/f"episode_{eid:06d}"/v/f"{frame:06d}.png")),cv2.COLOR_BGR2RGB) for v in manifest["views"]]
                h,w=z["colors"].shape[1:3]
                rendered=[project(points,colors,z["intrinsics"][i],z["cameras"][i],(h,w)) for i in range(3)]
                novel=project(points,colors,k_novel,oblique,(h0,w0))
                label=f"{a.model.upper()} ep{eid:03d} f{frame:03d} t={frame/manifest['source_fps']:.2f}s"
                top=np.hstack([tile(im,f"REAL {v} | {label}" if i==0 else f"REAL {v}") for i,(im,v) in enumerate(zip(reals,manifest["views"]))])
                mid=np.hstack([tile(im,f"{a.model.upper()} fused cloud: {v} view") for im,v in zip(rendered,manifest["views"])])
                bottom=np.hstack([tile(crop(reals[0]),"REAL front: fixed rack crop"),tile(crop(rendered[0]),"Cloud: same crop"),tile(novel,"Cloud: fixed novel view (+18 deg)")])
                canvas=np.vstack((top,mid,bottom))
                writer.stdin.write(canvas.tobytes())
                if count in [0,len(frames)//2,len(frames)-1]:
                    cv2.imwrite(str(a.output/f"{a.model}_ep{eid:06d}_frame{frame:06d}.jpg"),cv2.cvtColor(canvas,cv2.COLOR_RGB2BGR))
                    save_ply(a.output/f"{a.model}_ep{eid:06d}_frame{frame:06d}.ply",points,colors)
                qa.append({"frame_index":frame,"finite_points_rendered":len(points)})
                if count%10==0:print(a.model,eid,count,len(frames),flush=True)
        finally:
            writer.stdin.close()
        if writer.wait()!=0:raise RuntimeError("Video encoder failed")
        report["episodes"]=[e for e in report["episodes"] if e["episode_id"]!=eid]
        report["episodes"].append({"episode_id":eid,"frames":len(frames),"source_duration":ep["length"]/manifest["source_fps"],
                                   "video_duration":len(frames)/manifest["playback_fps"],"video":outfile.name,
                                   "fixed_novel_camera":oblique.tolist(),"fixed_novel_intrinsics":k_novel.tolist(),"frames_qa":qa})
        (a.output/f"{a.model}_render_report.json").write_text(json.dumps(report,indent=2))
        print("VIDEO_COMPLETE",outfile,flush=True)
if __name__=="__main__":main()
