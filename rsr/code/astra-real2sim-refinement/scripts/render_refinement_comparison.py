"""Produce an exactly time-aligned real/Blender/MuJoCo video from accepted physics states."""
import argparse,json,shutil,subprocess
from pathlib import Path
import av,cv2,numpy as np
from modeling_agent.refinement.evaluation import Video
from modeling_agent.storage import atomic_json
from modeling_agent.refinement.data import sha_file

def main():
    p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);p.add_argument("--episode",type=int,default=0)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--blender",type=Path,required=True);p.add_argument("--state-file",type=Path);p.add_argument("--samples",type=int,default=2);p.add_argument("--device",choices=["CPU","CUDA"],default="CPU");a=p.parse_args()
    a.run=a.run.resolve();a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=True)
    state=json.loads((a.state_file if a.state_file else a.run/"state.json").read_text())
    if state["status"]!="waiting_for_agent":raise RuntimeError("Wait for the gate before rendering the accepted result")
    revision=a.run/"revisions"/state["accepted_revision"]
    episode=Path(state["accepted_evaluation"])/f"episode_{a.episode:06d}"
    scratch=a.output/".frames"
    if scratch.exists():raise ValueError("Scratch directory already exists; inspect before retry")
    command=[str(a.blender.resolve()),"--background","--disable-autoexec","--python-exit-code","1","--python",str(Path(__file__).with_name("render_blender_states.py").resolve()),"--",
             "--scene-spec",str(revision/"scene.json"),"--episode-dir",str(episode),"--frames","all","--output",str(scratch),
             "--save-scene",str(a.output/"scene.blend"),"--samples",str(a.samples),"--device",a.device]
    with (a.output/"blender.log").open("w") as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    z=np.load(episode/"rollout.npz");n=len(z["time"]);video_path=a.output/".real_blender_mujoco.mp4";writer=Video(video_path,960,720,30);selected=[]
    source_video=episode/"real_sim.mp4"
    generated_source=False
    if not source_video.exists():
        from modeling_agent.refinement.runtime import Simulator
        from modeling_agent.refinement.data import read_episodes,frames,VIEWS
        from modeling_agent.refinement.evaluation import renderer_for,render_view
        from modeling_agent.refinement.observations import SCOPES,geom_ids
        import mujoco
        cfg=json.loads((a.run/"config.json").read_text());e=read_episodes(cfg["dataset"],[a.episode])[0]
        scene=json.loads((revision/"scene.json").read_text());sim=Simulator(scene,revision/"scene.xml")
        initial=json.loads((a.run/"observations"/f"episode_{a.episode:06d}"/"initial_state.json").read_text())["poses"]
        sim.reset(e["state"][0],initial,episode_index=a.episode)
        renderer,option=renderer_for(sim);ids=[geom_ids(sim.model,scope) for scope in SCOPES]
        source_video=a.output/".real_sim_source.mp4";generated_source=True;source=Video(source_video,960,480,30)
        real={v:iter(frames(e,v)) for v in VIEWS}
        try:
            for i in range(n):
                sim.data.qpos[:]=z["qpos"][i];mujoco.mj_forward(sim.model,sim.data)
                rr=[];ss=[]
                for v in ["front","left","right"]:
                    frame_index,rgb=next(real[v]);assert frame_index==i
                    rendered,_=render_view(renderer,option,sim,v,ids);rr.append(rgb);ss.append(rendered)
                top=np.concatenate(rr,axis=1);bottom=np.concatenate(ss,axis=1)
                cv2.putText(top,"REAL | front / left / right",(8,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,80,80),1)
                cv2.putText(bottom,"MUJOCO: action-driven physics",(8,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,80,80),1)
                source.write(np.concatenate([top,bottom],axis=0))
        finally:source.close();renderer.close()
    try:
        with av.open(str(source_video)) as video:
            for i,frame in enumerate(video.decode(video=0)):
                real_sim=frame.to_ndarray(format="rgb24")
                blender=[]
                for view in ["front","left","right"]:
                    path=scratch/(view+"_cam")/f"{i:06d}.png";rgb=cv2.imread(str(path))
                    if rgb is None:raise ValueError(f"Missing Blender frame {path}")
                    blender.append(cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB))
                middle=np.concatenate(blender,axis=1)
                cv2.putText(middle,"BLENDER: same MuJoCo states",(8,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,80,80),1)
                combined=np.concatenate([real_sim[:240],middle,real_sim[240:]],axis=0)
                writer.write(combined)
                if i in {0,n//2,n-1}:selected.append(cv2.resize(combined,(480,360)))
            if i+1!=n:raise ValueError("Source comparison frame count mismatch")
    finally:writer.close()
    with av.open(str(video_path)) as video:count=sum(1 for _ in video.decode(video=0))
    if count!=n:raise ValueError("Encoded comparison frame count mismatch")
    video_path.replace(a.output/"real_blender_mujoco.mp4")
    cv2.imwrite(str(a.output/"contact_sheet.jpg"),cv2.cvtColor(np.concatenate(selected,axis=1),cv2.COLOR_RGB2BGR))
    atomic_json(a.output/"manifest.json",{"episode":a.episode,"frames":n,"fps":30,"revision":state["accepted_revision"],
        "rows":["real","blender_cycles","mujoco"],"columns":["front","left","right"],
        "blender_samples":a.samples,"blender_device":a.device,
        "state_snapshot":str(a.state_file.resolve()) if a.state_file else None,
        "blender_bridge":json.loads((scratch/"render_manifest.json").read_text()),
        "bridge_source_sha256":{name:sha_file(Path(__file__).with_name(name)) for name in ["render_blender_states.py","blender_refinement_assets.py","render_refinement_comparison.py"]},
        "scene_spec":str(revision/"scene.json"),"scene_spec_sha256":sha_file(revision/"scene.json"),
        "rollout_sha256":sha_file(episode/"rollout.npz"),
        "protocol_hash":json.loads((Path(state["accepted_evaluation"])/"evaluation.json").read_text())["protocol_hash"],
        "all_simulated_rows_share_link_and_camera_state":True,"physical_state_source":str(episode/"rollout.npz"),
        "photometric_metrics_not_computed_from_compressed_comparison":True})
    assert scratch.resolve().parent==a.output and not scratch.is_symlink()
    shutil.rmtree(scratch)
    if generated_source:source_video.unlink()
    print("VERIFIED_VIDEO",a.output/"real_blender_mujoco.mp4",count,flush=True)
if __name__=="__main__":main()
