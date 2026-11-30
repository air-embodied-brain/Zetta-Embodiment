"""Render integrated rigid dynamics, or run them interactively in the viewer."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw" if "--live" in sys.argv or sys.platform != "linux" else "egl")

import av
import cv2
import imageio_ffmpeg
import mujoco
import numpy as np

from simulate_mujoco_physics import set_control


def video_writer(path,width,height,fps):
    stream=imageio_ffmpeg.write_frames(str(path),(width,height),fps=fps,codec="libx264",pix_fmt_in="rgb24",pix_fmt_out="yuv420p",
        macro_block_size=1,ffmpeg_log_level="error",output_params=["-crf","18","-preset","fast","-movflags","+faststart"])
    stream.send(None)
    return stream


def live_view(directory):
    from mujoco import viewer
    report=json.loads((directory/"physics_model.json").read_text())
    model=mujoco.MjModel.from_xml_path(str(directory/"model.xml"))
    data=mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model,data,0)
    controls=np.load(directory/"controls.npz")
    set_control(model,data,controls,0)
    for _ in range(round(.25/model.opt.timestep)):
        mujoco.mj_step(model,data)
    data.time=0
    with viewer.launch_passive(model,data) as window:
        window.opt.geomgroup[3]=0
        start=time.monotonic()
        while window.is_running():
            target_time=time.monotonic()-start
            for _ in range(min(100,max(1,int((target_time-data.time)/model.opt.timestep)))):
                frame=data.time*report["fps"]
                index=min(int(frame),report["frames"]-1)
                set_control(model,data,controls,index,frame-int(frame) if index<report["frames"]-1 else 0)
                mujoco.mj_step(model,data)
            window.sync()
            time.sleep(.005)


def render(directory, preview=False, source_artifacts=None):
    report=json.loads((directory/"physics_model.json").read_text())
    dynamics=json.loads((directory/"dynamics_report.json").read_text())
    sequence=np.load(directory/"dynamics.npz")
    model=mujoco.MjModel.from_xml_path(str(directory/"model.xml"))
    data=mujoco.MjData(model)
    source=source_artifacts or (directory.parent if (directory.parent/"real_rgb/front.mp4").is_file() else Path(report["source_artifacts"]))
    width,height,fps=report["width"],report["height"],report["fps"]
    frames=len(sequence["qpos"])
    output=directory/"videos"
    output.mkdir(exist_ok=True)
    evidence=directory/"evidence"
    evidence.mkdir(exist_ok=True)
    samples=sorted({0,frames//4,frames//2,3*frames//4,frames-1})
    camera_views=("front","left","right")
    hidden_ids={view:{mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,name)
                     for name in report.get("hidden_geoms_by_view",{}).get(view,[])} for view in camera_views}
    captures={}
    for kind in ("real_rgb","sim_rgb"):
        for view in camera_views:
            cap=cv2.VideoCapture(str(source/kind/(view+".mp4")))
            if not cap.isOpened():
                raise ValueError("Source video missing: "+str(source/kind/(view+".mp4")))
            captures[kind,view]=cap
    settings=mujoco.MjvOption()
    settings.geomgroup[3]=0
    streams={} if preview else {view:video_writer(output/(view+".mp4"),width,height,fps) for view in camera_views}
    grid=None if preview else video_writer(directory/"comparison_9_views.mp4",width*3,height*3+112,fps)
    stds=[]
    try:
        with mujoco.Renderer(model,height=height,width=width) as renderer:
            for index in samples if preview else range(frames):
                data.qpos[:]=sequence["qpos"][index]
                data.qvel[:]=sequence["qvel"][index]
                data.mocap_pos[:]=sequence["mocap_pos"][index]
                data.mocap_quat[:]=sequence["mocap_quat"][index]
                mujoco.mj_forward(model,data)
                rows=[[],[],[]]
                for view in camera_views:
                    renderer.update_scene(data,camera=view,scene_option=settings)
                    if hidden_ids[view]:
                        for geom in renderer.scene.geoms[:renderer.scene.ngeom]:
                            if geom.objtype==mujoco.mjtObj.mjOBJ_GEOM and geom.objid in hidden_ids[view]:
                                geom.rgba[3]=0
                    rgb=renderer.render().copy()
                    stds.append(float(rgb.std()))
                    if view in streams:
                        streams[view].send(rgb)
                    if index in samples:
                        cv2.imwrite(str(evidence/f"{view}_{index:06d}.png"),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
                    rows[2].append(rgb)
                    for row,kind in enumerate(("real_rgb","sim_rgb")):
                        cap=captures[kind,view]
                        if preview:
                            cap.set(cv2.CAP_PROP_POS_FRAMES,index)
                        valid,frame=cap.read()
                        if not valid:
                            raise ValueError("Missing source video frame")
                        rows[row].append(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                canvas=np.full((height*3+112,width*3,3),24,dtype=np.uint8)
                cv2.putText(canvas,f"{report['task']} | frame {index} | {index/fps:.2f}s | Front / Left / Right",(10,19),cv2.FONT_HERSHEY_SIMPLEX,.5,(235,235,235),1,cv2.LINE_AA)
                labels=["REAL", "BLENDER SOURCE", "MUJOCO RIGID DYNAMICS | finite-force motors | no liquid model"]
                if report.get("source_task_status")=="failed":
                    labels[1]+=" (failed source reconstruction)"
                for row in range(3):
                    y=28+row*(height+28)
                    cv2.putText(canvas,labels[row],(10,y+19),cv2.FONT_HERSHEY_SIMPLEX,.5,(235,235,235),1,cv2.LINE_AA)
                    canvas[y+28:y+28+height]=np.concatenate(rows[row],axis=1)
                if grid:
                    grid.send(canvas)
                if index in samples:
                    cv2.imwrite(str(evidence/f"comparison_{index:06d}.jpg"),cv2.cvtColor(canvas,cv2.COLOR_RGB2BGR))
                if index%200==0:
                    print("PHYSICS_RENDER",report["task"],index,"/",frames,flush=True)
    finally:
        for stream in streams.values():
            stream.close()
        if grid:
            grid.close()
        for cap in captures.values():
            cap.release()
    verified=[]
    if not preview:
        for path in [output/(v+".mp4") for v in camera_views]+[directory/"comparison_9_views.mp4"]:
            count=0
            max_error=0.0
            with av.open(str(path)) as container:
                for index,frame in enumerate(container.decode(video=0)):
                    assert frame.pts is not None
                    max_error=max(max_error,abs(float(frame.pts*frame.time_base)-index/fps))
                    assert float(frame.to_ndarray(format="rgb24").std())>5
                    count+=1
            assert count==frames and max_error<1e-5
            verified.append({"file":str(path.relative_to(directory)),"frames":count,"maximum_timestamp_error_s":max_error})
    result={"task":report["task"],"preview":preview,"videos":verified,"minimum_render_rgb_std":min(stds),
            "rendered_from":"MuJoCo-integrated qpos and qvel cache","physics_finite":dynamics["finite_state_checks_passed"]}
    (directory/("preview_report.json" if preview else "video_verification.json")).write_text(json.dumps(result,indent=2))
    print("PHYSICS_VIDEOS_COMPLETE",report["task"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--task-dir",type=Path,required=True)
    parser.add_argument("--preview",action="store_true")
    parser.add_argument("--live",action="store_true")
    parser.add_argument("--source-artifacts",type=Path,help="Override source real/sim video location after moving the package")
    args=parser.parse_args()
    if args.live:
        live_view(args.task_dir)
    else:
        render(args.task_dir,args.preview,args.source_artifacts)
