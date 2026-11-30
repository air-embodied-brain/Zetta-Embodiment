"""Visualize joint reconstruction, time slices, and the all-time cloud union."""
import argparse,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/".runtime/reconstruction_deps"))
import cv2
import imageio_ffmpeg
import numpy as np
from render_reconstruction_review import project,tile,camera_at,save_ply

def viewpoint(z,angle=18):
    points=z["points"][0];rgb=z["colors"][0];h,w=rgb.shape[:2]
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    mask=(hsv[...,0]>18)&(hsv[...,0]<40)&(hsv[...,1]>100)&(hsv[...,2]>70)&np.isfinite(points).all(-1)
    center=np.median(points[mask],axis=0)
    th=np.deg2rad(angle);rot=np.array([[np.cos(th),0,np.sin(th)],[0,1,0],[-np.sin(th),0,np.cos(th)]])
    eye=center+rot@(-center)
    k=z["intrinsics"][0].copy();k[0,2]=w/2;k[1,2]=h/2;k[:2,:2]*=1.7
    return camera_at(eye,center),k,(h,w),center

def cloud(z):
    points=z["points"].reshape(-1,3);colors=z["colors"].reshape(-1,3)
    valid=np.isfinite(points).all(1)
    return points[valid],colors[valid]

def merged_cloud(base,frames,max_points=1000000):
    chunks=[];colors=[];counts=[]
    per_frame=max_points//len(frames)
    rng=np.random.default_rng(20260921)
    # Seeded uniform random display sample across times; avoid regular pixel-grid aliasing.
    for f in frames:
        with np.load(base/f"{f:06d}.npz") as z:p,c=cloud(z)
        counts.append(len(p))
        ids=rng.choice(len(p),size=min(len(p),per_frame),replace=False)
        chunks.append(p[ids]);colors.append(c[ids])
    return np.concatenate(chunks),np.concatenate(colors),counts

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--joint",type=Path,required=True)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--model",required=True)
    p.add_argument("--episodes",nargs="+",type=int)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((a.inputs/"manifest.json").read_text())
    report={"model":a.model,"confidence_filter":"none","per_frame_registration":"none",
            "global_cloud":"seeded uniform random display sample of all finite points at all sampled times; moving poses overlap",
            "rows":["real front/left/right","joint model time slice: front/left/right",
                    "independent baseline fixed novel / joint time slice fixed novel / all-time union orbit"],
            "episodes":[]}
    ff=imageio_ffmpeg.get_ffmpeg_exe()
    for ep in manifest["episodes"]:
        eid=ep["episode_id"]
        if a.episodes and eid not in a.episodes:continue
        frames=ep["frame_indices"];base=a.joint/f"episode_{eid:06d}";old=a.baseline/f"episode_{eid:06d}"
        summary=json.loads((base/"joint_summary.json").read_text())
        assert summary["forward_calls"]==1 and summary["input_images"]==3*len(frames)
        all_p,all_c,counts=merged_cloud(base,frames)
        ply=a.output/f"{a.model}_ep{eid:06d}_joint_all_times.ply"
        save_ply(ply,all_p,all_c,max_points=len(all_p))
        with np.load(base/f"{frames[0]:06d}.npz") as z:
            joint_novel,jk,jhw,center=viewpoint(z)
        with np.load(old/f"{frames[0]:06d}.npz") as z:
            old_novel,ok,ohw,_=viewpoint(z)
        video=a.output/f"{a.model}_ep{eid:06d}_joint_full_sequence.mp4"
        writer=subprocess.Popen([ff,"-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24",
            "-s","1440x1170","-r",str(manifest["source_fps"]),"-i","-","-an","-c:v","libx264",
            "-preset","fast","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(video)],stdin=subprocess.PIPE)
        emitted=0
        try:
            for idx,f in enumerate(frames):
                with np.load(base/f"{f:06d}.npz") as z:
                    points,colors=cloud(z)
                    h,w=z["colors"].shape[1:3]
                    rendered=[project(points,colors,z["intrinsics"][i],z["cameras"][i],(h,w)) for i in range(3)]
                with np.load(old/f"{f:06d}.npz") as z:bp,bc=cloud(z)
                real=[cv2.cvtColor(cv2.imread(str(a.inputs/f"episode_{eid:06d}"/v/f"{f:06d}.png")),cv2.COLOR_BGR2RGB) for v in manifest["views"]]
                current=project(points,colors,jk,joint_novel,jhw)
                baseline=project(bp,bc,ok,old_novel,ohw)
                theta=np.deg2rad(18+25*np.sin(2*np.pi*idx/max(1,len(frames)-1)))
                rot=np.array([[np.cos(theta),0,np.sin(theta)],[0,1,0],[-np.sin(theta),0,np.cos(theta)]])
                orbit=camera_at(center+rot@(-center),center)
                union=project(all_p,all_c,jk,orbit,jhw)
                label=f"{a.model.upper()} ep{eid:03d} f{f:03d} t={f/manifest['source_fps']:.2f}s"
                top=np.hstack([tile(im,f"REAL {v} | {label}" if i==0 else f"REAL {v}") for i,(im,v) in enumerate(zip(real,manifest["views"]))])
                mid=np.hstack([tile(im,f"JOINT {len(frames)*3} images: {v} time slice") for im,v in zip(rendered,manifest["views"])])
                bottom=np.hstack([tile(baseline,"BEFORE: 3 images per time | fixed view"),
                                   tile(current,"NOW: all images jointly | fixed view"),
                                   tile(union,"ALL TIMES MERGED | orbit; motion ghosts")])
                canvas=np.vstack((top,mid,bottom))
                repeats=(frames[idx+1] if idx+1<len(frames) else ep["length"])-f
                for _ in range(repeats):writer.stdin.write(canvas.tobytes())
                emitted+=repeats
                if idx in [0,len(frames)//2,len(frames)-1]:
                    cv2.imwrite(str(a.output/f"{a.model}_ep{eid:06d}_joint_f{f:06d}.jpg"),cv2.cvtColor(canvas,cv2.COLOR_RGB2BGR))
                if idx%10==0:print(a.model,eid,idx,len(frames),flush=True)
        finally:writer.stdin.close()
        assert writer.wait()==0 and emitted==ep["length"]
        report["episodes"].append({"episode_id":eid,"video":video.name,"ply":ply.name,
            "reconstruction_timestamps":len(frames),"input_images":3*len(frames),"model_forward_calls":1,
            "video_frames":emitted,"video_fps":manifest["source_fps"],"duration_seconds":emitted/manifest["source_fps"],
            "all_times_raw_points":sum(counts),"all_times_display_points":len(all_p),
            "fixed_joint_novel_camera":joint_novel.tolist(),"fixed_baseline_novel_camera":old_novel.tolist()})
        (a.output/f"{a.model}_joint_render.json").write_text(json.dumps(report,indent=2))
        print("VIDEO_COMPLETE",video,flush=True)
if __name__=="__main__":main()
