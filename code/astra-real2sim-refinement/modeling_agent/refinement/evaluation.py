"""Evaluate all recorded transitions and views; persist exact metrics and evidence."""
from pathlib import Path
import json,os,multiprocessing
from concurrent.futures import ProcessPoolExecutor
import av
import cv2
import mujoco
import numpy as np
from ..storage import atomic_json
from .data import VIEWS,frames,frame_at
from .observations import SCOPES,geom_ids,load_masks
from .runtime import Simulator
from .state_cache import load_trajectory
from .metrics import image_metrics,mask_iou,frame_loss,worst_windows

class Video:
    def __init__(self,path,width,height,fps=30):
        self.container=av.open(str(path),"w")
        self.stream=self.container.add_stream("libx264",rate=fps)
        self.stream.width=width;self.stream.height=height;self.stream.pix_fmt="yuv420p"
        self.stream.options={"crf":"20","preset":"fast"}
        self.stream.thread_count=2
    def write(self,rgb):
        frame=av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb),format="rgb24")
        for packet in self.stream.encode(frame):self.container.mux(packet)
    def close(self):
        for packet in self.stream.encode():self.container.mux(packet)
        self.container.close()

def renderer_for(sim):
    renderer=mujoco.Renderer(sim.model,height=240,width=320)
    option=mujoco.MjvOption();option.geomgroup[:]=0;option.geomgroup[2]=1
    return renderer,option

def render_view(renderer,option,sim,view,ids):
    renderer.disable_segmentation_rendering()
    renderer.update_scene(sim.data,camera=view+"_cam",scene_option=option)
    rgb=renderer.render().copy()
    renderer.enable_segmentation_rendering()
    renderer.update_scene(sim.data,camera=view+"_cam",scene_option=option)
    seg=renderer.render().copy()
    masks=np.stack([np.isin(seg[:,:,0],group)&(seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM)) for group in ids])
    renderer.disable_segmentation_rendering()
    return rgb,masks

def _evaluate_serial(scene,model_path,episodes,obs_root,out,protocol_hash,write_videos=True,report_name="evaluation.json",reuse_physics=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    per_episode=[];windows=[]
    for episode in episodes:
        eid=episode["index"];obs=Path(obs_root)/f"episode_{eid:06d}";dest=out/f"episode_{eid:06d}";dest.mkdir(exist_ok=True)
        sim=Simulator(scene,model_path)
        initial=json.loads((obs/"initial_state.json").read_text())["poses"]
        rollout,physics=load_trajectory(reuse_physics,scene,sim,episode,initial) if reuse_physics else sim.rollout(episode,dest,initial)
        renderer,option=renderer_for(sim);ids=[geom_ids(sim.model,s) for s in SCOPES]
        masks={v:load_masks(obs/f"{v}_observations.npz") for v in VIEWS}
        readers={v:iter(frames(episode,v)) for v in VIEWS}
        all_metrics=[];all_ious=[];all_loss=[];real_colors=[];sim_colors=[]
        video=Video(dest/"real_sim.mp4",960,480,episode["fps"]) if write_videos else None
        try:
            for i in range(episode["length"]):
                sim.data.qpos[:]=rollout["qpos"][i];mujoco.mj_forward(sim.model,sim.data)
                if reuse_physics:
                    rollout['camera_position'][i]=sim.data.cam_xpos
                    rollout['camera_rotation'][i]=sim.data.cam_xmat.reshape(-1,3,3)
                row_real=[];row_sim=[];ms=[];ious=[];loss=[];rc=[];sc=[]
                for v in VIEWS:
                    j,real=next(readers[v])
                    if j!=i:raise ValueError("Frame mismatch")
                    rgb,sm=render_view(renderer,option,sim,v,ids);rm,conf,_=masks[v]
                    met=image_metrics(real,rgb)
                    overlap=[mask_iou(r,s) if c>0 else None for r,s,c in zip(rm[i],sm,conf[i])]
                    ms.append([met["mse"],met["psnr"],met["ssim"]]);ious.append([np.nan if x is None else x for x in overlap])
                    loss.append(frame_loss(met,overlap,conf[i]))
                    rc.append([real[m].mean(axis=0).tolist() if m.any() else [np.nan]*3 for m in rm[i]])
                    sc.append([rgb[m].mean(axis=0).tolist() if m.any() else [np.nan]*3 for m in sm])
                    row_real.append(real);row_sim.append(rgb)
                if video:
                    combined=np.concatenate([np.concatenate(row_real,axis=1),np.concatenate(row_sim,axis=1)],axis=0)
                    cv2.putText(combined,f"REAL ep {eid} frame {i}",(8,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,80,80),1)
                    cv2.putText(combined,"MUJOCO action-conditioned",(8,260),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,80,80),1)
                    video.write(combined)
                all_metrics.append(ms);all_ious.append(ious);all_loss.append(loss);real_colors.append(rc);sim_colors.append(sc)
        finally:
            renderer.close()
            if video:video.close()
        if reuse_physics:
            np.savez_compressed(dest/'rollout.npz',**rollout);atomic_json(dest/'physics.json',physics)
        rgb=np.array(all_metrics);iou=np.array(all_ious);loss=np.array(all_loss);score=loss.mean(axis=1)
        np.savez_compressed(dest/"metrics.npz",time=episode["time"],rgb=rgb,mask_iou=iou,loss=loss,
                            real_color=np.array(real_colors),sim_color=np.array(sim_colors))
        worst=worst_windows(score,episode["fps"])
        for w in worst:w.update(episode=eid,view=VIEWS[int(np.mean(loss[w["start"]:w["stop"]],axis=0).argmax())])
        windows.extend(worst)
        mean_iou=[float(np.nanmean(iou[:,:,k])) if np.isfinite(iou[:,:,k]).any() else None for k in range(len(SCOPES))]
        report={"episode":eid,"frames":episode["length"],"mean_loss":float(score.mean()),"psnr":float(rgb[:,:,1].mean()),
                "ssim":float(rgb[:,:,2].mean()),"mask_iou":mean_iou,"mask_coverage":[int(np.isfinite(iou[:,:,k]).sum()) for k in range(len(SCOPES))],
                "worst_window_loss":worst[0]["mean_loss"],"physics":physics}
        atomic_json(dest/"summary.json",report);per_episode.append(report)
        print(f"EVALUATED episode={eid} loss={report['mean_loss']:.6f} psnr={report['psnr']:.3f} iou={mean_iou}",flush=True)
    windows.sort(key=lambda w:-w["mean_loss"])
    result={"protocol_hash":protocol_hash,"renderer":"mujoco","episodes":per_episode,
            "mean_loss":float(np.mean([e["mean_loss"] for e in per_episode])),
            "psnr":float(np.mean([e["psnr"] for e in per_episode])),
            "ssim":float(np.mean([e["ssim"] for e in per_episode])),
            "worst_windows":windows[:20],"scope":f"All {len(episodes)} episodes are development/refinement data, not a held-out generalization benchmark"}
    atomic_json(out/report_name,result);return result

def _initialize_worker(devices):
    os.environ['MUJOCO_EGL_DEVICE_ID']=str(devices.get(timeout=20))
    cv2.setNumThreads(2)

def _evaluate_worker(task):
    scene,model_path,episode,obs_root,out,protocol_hash,write_videos,reuse_physics=task
    return _evaluate_serial(scene,model_path,[episode],obs_root,out,protocol_hash,write_videos,
                            report_name=f".worker_report_{episode['index']:06d}.json",reuse_physics=reuse_physics)

def evaluate(scene,model_path,episodes,obs_root,out,protocol_hash,write_videos=True,workers=1,devices=None,reuse_physics=None):
    ids=[e['index'] for e in episodes]
    if not ids or len(ids)!=len(set(ids)):raise ValueError('Evaluation needs unique episodes')
    if not 1<=int(workers)<=8:raise ValueError('Evaluation workers must be 1..8')
    if int(workers)==1:return _evaluate_serial(scene,model_path,episodes,obs_root,out,protocol_hash,write_videos,reuse_physics=reuse_physics)
    devices=[int(x) for x in (devices or [0])]
    if not devices or any(x<0 for x in devices):raise ValueError('Invalid rendering devices')
    out=Path(out);out.mkdir(parents=True,exist_ok=True);count=min(int(workers),len(episodes))
    context=multiprocessing.get_context('spawn');queue=context.Queue()
    for i in range(count):queue.put(devices[i%len(devices)])
    tasks=[(scene,str(model_path),e,str(obs_root),str(out),protocol_hash,write_videos,reuse_physics) for e in episodes]
    try:
        with ProcessPoolExecutor(max_workers=count,mp_context=context,initializer=_initialize_worker,initargs=(queue,)) as pool:
            reports=list(pool.map(_evaluate_worker,tasks))
    finally:queue.close();queue.join_thread()
    results=[r['episodes'][0] for r in reports];windows=[w for r in reports for w in r['worst_windows']]
    if [r['episode'] for r in results]!=ids:raise ValueError('Parallel evaluation coverage mismatch')
    windows.sort(key=lambda w:-w['mean_loss'])
    result={'protocol_hash':protocol_hash,'renderer':'mujoco','episodes':results,
            'mean_loss':float(np.mean([e['mean_loss'] for e in results])),
            'psnr':float(np.mean([e['psnr'] for e in results])),'ssim':float(np.mean([e['ssim'] for e in results])),
            'worst_windows':windows[:20],'scope':f'All {len(episodes)} episodes are development/refinement data, not a held-out generalization benchmark',
            'evaluation_workers':count,'render_devices':devices}
    atomic_json(out/'evaluation.json',result)
    for eid in ids:(out/f'.worker_report_{eid:06d}.json').unlink(missing_ok=True)
    return result

def evidence(scene,model_path,episodes,obs_root,evaluation_dir,window,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    episode=next(e for e in episodes if e["index"]==window["episode"])
    obs=Path(obs_root)/f"episode_{episode['index']:06d}"
    z=np.load(Path(evaluation_dir)/f"episode_{episode['index']:06d}"/"rollout.npz")
    sim=Simulator(scene,model_path);sim.reset(episode["state"][0],json.loads((obs/"initial_state.json").read_text())["poses"],episode_index=episode["index"])
    renderer,option=renderer_for(sim);ids=[geom_ids(sim.model,s) for s in SCOPES]
    masks={v:load_masks(obs/f"{v}_observations.npz")[0] for v in VIEWS}
    readers={v:iter(frames(episode,v)) for v in VIEWS};poster=[]
    wanted={window["start"],(window["start"]+window["stop"]-1)//2,window["stop"]-1}
    video=Video(out/"worst_clip.mp4",960,720,episode["fps"])
    try:
        for i in range(window["stop"]):
            real={v:next(readers[v])[1] for v in VIEWS}
            if i<window["start"]:continue
            sim.data.qpos[:]=z["qpos"][i];mujoco.mj_forward(sim.model,sim.data)
            sims=[];overlays=[]
            for v in VIEWS:
                rgb,sm=render_view(renderer,option,sim,v,ids);sims.append(rgb)
                overlay=real[v].copy()
                # Green: real mask. Magenta: simulated mask. White: overlap.
                rr=masks[v][i].any(axis=0);ss=sm.any(axis=0)
                overlay[rr]=[20,240,20];overlay[ss]=[240,20,240];overlay[rr&ss]=[250,250,250]
                overlays.append(overlay)
            frame=np.concatenate([np.concatenate(list(real.values()),axis=1),np.concatenate(sims,axis=1),np.concatenate(overlays,axis=1)],axis=0)
            video.write(frame)
            if i in wanted:
                cv2.imwrite(str(out/f"frame_{i:06d}.jpg"),cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
                poster.append(cv2.resize(frame,(480,360)))
        if poster:cv2.imwrite(str(out/"contact_sheet.jpg"),cv2.cvtColor(np.concatenate(poster,axis=1),cv2.COLOR_RGB2BGR))
    finally:renderer.close();video.close()
    atomic_json(out/"window.json",window)
    return str(out/"contact_sheet.jpg")
