#!/usr/bin/env python3
"""Export verified PourWater journal trajectories into the LeRobot v3 training format."""
import argparse, hashlib, json, math, shutil, sqlite3, subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
from robots.arx.pi05.execution import ExecutionConfig, PolicyExecution

FPS=20
PROMPT="Pour water from the kettle into the cup, then pick up the cup."
CAMERAS={"head":"front_rgb","left_wrist":"left_rgb","right_wrist":"right_rgb"}
CRITERIA=["kettle_lifted_5cm","fluid_in_cup_and_cup_upright","cup_lifted_5cm"]
VALUE_FIELDS=["observation.state","source.eef_pose","action"]
ROOT=None

def get(p):
    return json.loads(p.read_text())

def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def final_eval(x):
    return x["evaluation"]["evaluation"]

def flags(x):
    return [bool(final_eval(x)["criteria"][k]["achieved"]) for k in CRITERIA]

def load_episode(receipt):
    r=get(receipt)
    source=ROOT/r["result"]
    result=get(source)
    assert result["status"]=="completed" and result["outcome"]["task_success"]==r["success"]
    records={"ObservationPublished":{},"private_evaluation":{},"rollout_geometry":{}}
    with sqlite3.connect(f"file:{source.parent/'private/gateway/journal.sqlite3'}?mode=ro",uri=True) as db:
        for kind,payload in db.execute(
            "select kind,payload from records where kind in (?,?,?) order by sequence",tuple(records)):
            row=json.loads(payload)
            index=row["step"] if kind=="private_evaluation" else row["step_index"]
            assert index not in records[kind],(source,index,kind)
            records[kind][index]=row if kind!="rollout_geometry" else row["geometry"]
    obs,evals,geo=records.values()
    end=max(evals)
    assert list(evals)==list(range(1,end+1)) and list(obs)==list(range(end+1))
    assert r["success"]==final_eval(evals[end])["success"]
    assert all(abs(o["simulation_time_s"]-i/FPS)<1.e-7 for i,o in obs.items())
    cutoff=end
    category="full_success"
    notes={}
    if not r["success"]:
        passing=[i for i in evals if all(flags(evals[i])[:2])]
        if not passing:
            return None, None, "never_passed_first_two"
        # Same near-cup measured closure marker as the Round 3 review. Independent
        # 5 mm lift onset also catches cup motion ahead of that marker.
        def started_cup(i):
            g=geo[i]
            held_near=(evals[i]["measured_state"][6]>-3.1 and
                       math.dist(g["left_gripper_pose"]["position_m"],
                                 g["task_objects"]["cup_red"]["position_m"])<.16)
            lift=final_eval(evals[i])["criteria"][CRITERIA[2]]["lift_m"]
            return held_near or lift>=.005
        grip_start=next((i for i in evals if started_cup(i)),end+1)
        keep=[i for i in passing if i<grip_start]
        if not keep:
            return None, None, "cup_attempt_precedes_passing_prefix"
        cutoff=keep[-1]
        category="kettle_lift_and_pour_prefix"
        notes=dict(first_cup_attempt_step=grip_start if grip_start<=end else None,
                   first_two_first_step=passing[0],
                   first_two_at_terminal=all(flags(evals[end])[:2]),
                   terminal_cup_lifted=flags(evals[end])[2])
    evaluation=final_eval(evals[cutoff])["criteria"]
    water=evaluation[CRITERIA[1]]
    assert all(flags(evals[cutoff])[:2]) and water["fluid_fraction"]>=.4 and water["spilled_fraction"]<.05
    job=get(source.parent.parent/"job.json")
    entry=dict(rollout=r["id"],source_scene=job["source"],source_result=str(source.relative_to(ROOT)),
               kind=category,task_success=r["success"],source_last_step=end,
               target_cutoff_step=cutoff,frames=cutoff,cutoff_capture=water["fluid_fraction"],
               cutoff_spill=water["spilled_fraction"],cutoff_progress=flags(evals[cutoff]),
               candidate=r["candidate"],environment_seed=job["environment_seed"],
               inference_seed=job["inference_seed"],**notes)
    return entry, (source.parent,obs,evals), None

def measured(folder,evals,end):
    private=folder/"private/gateway"
    config=ExecutionConfig.model_validate_json((private/"pi05_execution.json").read_text())
    contract=type("TrainingStateContract",(),{"state_profile":config.calibration.state_profile})()
    execution=PolicyExecution(config,contract)
    with (private/"pi05_predictions.jsonl").open() as f:
        at_reset=json.loads(next(f))
    reset=execution.model_state(at_reset["measured_state14"])
    np.testing.assert_allclose(reset,at_reset["model_state17"],atol=1e-6,rtol=0)
    command=np.asarray([at_reset["measured_state14"]]+[evals[i]["measured_state"] for i in range(1,end+1)])
    states=np.stack([execution.model_state(a) for a in command])
    matrices=np.empty((len(states),2,4,4),np.float64)
    for side,arm in enumerate((config.calibration.left,config.calibration.right)):
        start=7*side
        joints=states[:,start:start+6] if arm.sdk_kinematics else command[:,start:start+6]
        solver=execution.adapter.solvers[side]
        l=np.linalg.inv(arm.control_from_training.matrix())
        r=np.linalg.inv(arm.training_tcp_from_control_tcp.matrix())
        for i,q in enumerate(joints):
            pos,rot,_=solver.fk(q)
            pose=np.eye(4)
            pose[:3,:3]=rot
            pose[:3,3]=pos
            matrices[i,side]=l@pose@r
    q=Rotation.from_matrix(matrices[:,:,:3,:3].reshape(-1,3,3)).as_quat().reshape(-1,2,4)
    # Match the positive-scalar wxyz convention and retain normalized rotations.
    q=np.concatenate([q[:,:,3:],q[:,:,:3]],axis=-1)
    q=np.where(q[:,:,:1]<0,-q,q)
    eef=np.concatenate([matrices[:,:,:3,3],q],axis=-1).astype(np.float32)
    act=np.concatenate([eef,states[:,[6,13],None]],axis=-1).reshape(-1,16)
    assert np.isfinite(states).all() and np.isfinite(eef).all()
    return states,eef.reshape(-1,14),act

def arrow(a):
    if a.ndim==1:
        return pa.array(a)
    return pa.FixedSizeListArray.from_arrays(pa.array(a.ravel()),a.shape[1])

def stats(a):
    a=np.asarray(a,dtype=np.float64)
    q=np.quantile(a,[.01,.10,.50,.90,.99],axis=0)
    return {"min":a.min(0).tolist(),"max":a.max(0).tolist(),"mean":a.mean(0).tolist(),
            "std":a.std(0).tolist(),"count":[len(a)],**dict(zip(["q01","q10","q50","q90","q99"],q.tolist()))}

def encode(folder, obs, count, key, path):
    path.parent.mkdir(parents=True,exist_ok=True)
    command=["ffmpeg","-hide_banner","-loglevel","error","-nostdin","-n","-f","image2pipe","-framerate","20",
             "-threads","1","-vcodec","png","-i","pipe:0","-an","-c:v","libx264","-threads","2",
             "-preset","veryfast","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(path)]
    images=folder/"private/gateway/public/images"
    check={0,count//2,count-1}
    refs={}
    with subprocess.Popen(command,stdin=subprocess.PIPE) as process:
        for i in range(count):
            camera=obs[i]["cameras"][key]
            assert (camera["width"],camera["height"])==(320,240)
            png=(images/(camera["content_id"]+".png")).read_bytes()
            assert hashlib.sha256(png).hexdigest()==camera["sha256"],(folder,key,i)
            if i in check: refs[i]=png
            process.stdin.write(png)
        process.stdin.close()
        assert process.wait()==0,path
    actual=0
    sample_psnr=[]
    with av.open(str(path)) as file:
        stream=file.streams.video[0]
        stream.codec_context.thread_count=1
        assert stream.average_rate==FPS and (stream.width,stream.height)==(320,240)
        for i,frame in enumerate(file.decode(video=0)):
            assert abs(float(frame.pts*frame.time_base)-i/FPS)<1e-7
            if i in refs:
                import io
                with av.open(io.BytesIO(refs[i]),format="png_pipe") as img:
                    original=next(img.decode(video=0)).to_ndarray(format="rgb24").astype(np.float32)
                pred=frame.to_ndarray(format="rgb24").astype(np.float32)
                mse=np.mean((original-pred)**2)
                sample_psnr.append(99. if mse==0 else float(20*np.log10(255/np.sqrt(mse))))
            actual+=1
    assert actual==count and len(sample_psnr)==len(check)
    return min(sample_psnr)

def item(work):
    entry,source,i,offset,out=work
    folder,obs,ev=source
    n=entry["frames"]
    state,eef,poses=measured(folder,ev,n)
    j=np.arange(n,dtype=np.int64)
    offsets=np.zeros((n,3),dtype=np.float32)
    masks=np.ones((n,17),dtype=bool)
    masks[:,14:]=False
    arrays={"observation.state":state[:-1],"source.eef_pose":eef[:-1],"action":poses[1:],
           "quality.state_valid":np.ones(n,bool),"quality.action_valid":np.ones(n,bool),"quality.valid":np.ones(n,bool),
           "next.done":j==n-1,"quality.camera_valid":np.ones((n,3),bool),
           "source.episode_index":np.full(n,int(entry["rollout"].split("-")[-1]),dtype=np.int64),
           "source.camera_frame_index":np.repeat(j[:,None],3,axis=1),"source.camera_offset_ms":offsets,
           "source.recording_frame_coordinate":j.astype(np.float64),"source.target_frame_coordinate":(j+1).astype(np.float64),
           "source.collection_index":np.zeros(n,np.int64),"timestamp":(j/FPS).astype(np.float32),"frame_index":j,
           "episode_index":np.full(n,i,dtype=np.int64),"index":j+offset,"task_index":np.zeros(n,np.int64),
           "source.simulation_time_s":j/FPS,"source.target_simulation_time_s":(j+1)/FPS,
           "source.state_valid_mask":masks,"source.height_imputed":np.ones(n,bool),
           "source.action_hold_mask":np.zeros((n,2),bool),"source.bridge_to_next":np.zeros(n,bool),
           "source.retained_rgb_frame_index":j,"source.observation_interpolated":np.zeros(n,bool),
           "source.target_interpolated":np.zeros(n,bool),"source.interpolation_weight":np.zeros(n,np.float64),
           "source.interpolation_bracket":np.column_stack([j,j])}
    record=out/f"data/chunk-000/file-{i:03d}.parquet"
    pq.write_table(pa.table({k:arrow(v) for k,v in arrays.items()}),record,compression="zstd")
    loaded=pq.ParquetFile(record).read()
    assert loaded.num_rows==n and loaded.column_names==list(arrays)
    for k in ("observation.state","source.eef_pose","action","source.target_frame_coordinate","index","next.done"):
        np.testing.assert_array_equal(np.asarray(loaded[k].to_pylist()),arrays[k])
    if n>1:
        # Check same-frame EEF and next-state action agree exactly wherever both exist.
        np.testing.assert_array_equal(poses[1:-1],arrays["action"][:-1])
    meta={"episode_index":i,"tasks":[PROMPT],"length":n,"data/chunk_index":0,"data/file_index":i,
          "dataset_from_index":offset,"dataset_to_index":offset+n,"meta/episodes/chunk_index":0,"meta/episodes/file_index":0}
    psnr={}
    for name,key in CAMERAS.items():
        leaf=f"videos/observation.images.{name}"
        video=out/leaf/f"chunk-000/file-{i:03d}.mp4"
        psnr[name]=encode(folder,obs,n,key,video)
        meta.update({f"{leaf}/chunk_index":0,f"{leaf}/file_index":i,
                     f"{leaf}/from_timestamp":0.,f"{leaf}/to_timestamp":n/FPS})
    for key in VALUE_FIELDS:
        for k,v in stats(arrays[key]).items():
            meta[f"stats/{key}/{k}"]=v
    print(f"{i:03d} {entry['rollout']} {entry['kind']} {n} frames",flush=True)
    return dict(entry,episode_index=i,dataset_from_index=offset,dataset_to_index=offset+n,
                split="train",rgb_sample_psnr_min=psnr),meta,{k:arrays[k] for k in VALUE_FIELDS},set(arrays)

def norms(a, minimum, state=False):
    lower,upper=(a.min(0),a.max(0)) if state else np.quantile(a,[.01,.99],axis=0)
    half=.55*np.maximum(upper-lower,minimum)
    mid=(lower+upper)/2
    return dict(mean=a.mean(0).tolist(),std=a.std(0).tolist(),q01=(mid-half).tolist(),q99=(mid+half).tolist())

def main():
    global ROOT
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--template",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    ROOT=a.run.resolve()
    receipts=sorted(ROOT.glob("rollouts/*/completed.json"))
    assert len(receipts)==286
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        plans=list(pool.map(load_episode,receipts))
    eligible=[(e,s) for e,s,_ in plans if e is not None]
    eligible.sort(key=lambda p:(not p[0]["task_success"],p[0]["rollout"]))
    counts=Counter(e["kind"] for e,_ in eligible)
    reject=Counter(reason for _,_,reason in plans if reason)
    assert counts["full_success"]==96 and len(eligible)>=126
    print("Selection",dict(counts),"Skipped",dict(reject),flush=True)
    out=a.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    for d in ("data/chunk-000","meta/episodes/chunk-000","provenance/code"):
        (out/d).mkdir(parents=True)
    items=[];offset=0
    for i,(entry,source) in enumerate(eligible):
        items.append((entry,source,i,offset,out))
        offset+=entry["frames"]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        results=list(pool.map(item,items))
    rows,meta,groups,columns=zip(*results)
    assert all(c==columns[0] for c in columns)
    info=get(a.template)
    info["features"]={k:v for k,v in info["features"].items() if k in columns[0] or k.startswith("observation.images.")}
    assert columns[0] <= set(info["features"])
    info.update(total_episodes=len(rows),total_frames=offset,total_tasks=1,
                splits={"train":f"0:{len(rows)}"})
    write(out/"meta/info.json",info)
    pq.write_table(pa.Table.from_pylist(meta),out/"meta/episodes/chunk-000/file-000.parquet")
    pq.write_table(pa.Table.from_pandas(pd.DataFrame({"task_index":[0]},index=[PROMPT]),preserve_index=True),
                   out/"meta/tasks.parquet")
    joined={k:np.concatenate([g[k] for g in groups]).astype(np.float64) for k in VALUE_FIELDS}
    write(out/"meta/stats.json",{k:stats(v) for k,v in joined.items()})
    write(out/"assets/lift/norm_stats.json",{"norm_stats":{
        "state":norms(joined["observation.state"],np.array([.02]*6+[.1]+[.02]*6+[.1,.02,.02,.1]),True),
        "actions":norms(joined["action"],np.tile([.01]*3+[.02]*4+[.1],2))}})
    write(out/"provenance/run_map.json",rows)
    write(out/"episode_ranges.json",{"episodes":rows})
    write(out/"split_episodes.json",{"train":list(range(len(rows))),"val":[]})
    summary={"format":"LeRobot-v3","rollouts_scored":len(receipts),"full_success":counts["full_success"],
             "partial_prefix":counts["kettle_lift_and_pour_prefix"],"episodes":len(rows),"frames":offset,
             "fps":FPS,"skipped":dict(reject),
             "prefix_terminal_first_two":sum(r.get("first_two_at_terminal",False) for r in rows),
             "all_rgb_frame_hashes_checked_before_encoding":True,
             "all_encoded_rgb_frames_decoded_and_timing_checked":True,
             "minimum_sampled_decoded_psnr_db":min(min(r["rgb_sample_psnr_min"].values()) for r in rows),
             "round3_deployment_manifest_sha256":sha(ROOT/"manifest.json"),
             "reference_meta_info_sha256":sha(a.template)}
    write(out/"validation_report.json",summary)
    write(out/"meta/conversion.json",{**summary,"task":"PourWater-Agent-Sim","instruction":PROMPT,
          "action_semantics":"next measured dual-arm EEF poses in Pi0.5 training frames (metres, wxyz) and SDK grippers",
          "cutoff":"For rejected full tasks, use the last frame passing kettle lift and pour before any near-cup closing or 5 mm physical cup rise; this frame provides only the final next-state target.",
          "auxiliary":"Head and lift values are the recorded Pi0.5 execution profile constants; validity mask marks them imputed.",
          "training_split":"all episodes","source_camera":"gateway observations by committed step; one derived H.264 encode"})
    write(out/"SIGNAL_SCHEMA.json",{"state_order":info["features"]["observation.state"]["names"],
          "action_order":info["features"]["action"]["names"],"semantics":get(out/"meta/conversion.json")})
    shutil.copy2(Path(__file__),out/"provenance/code/export_pourwater_agent_sim.py")
    (out/"README.md").write_text(
        f"# PourWater-Agent-Sim\n\n{len(rows)} episodes and {offset} frames at 20 Hz.\n"
        f"{counts['full_success']} full successes and {counts['kettle_lift_and_pour_prefix']} prefixes. "
        "The run map labels full successes and prefixes. A prefix ends before the first measured cup-grasp or lift attempt, "
        "with both earlier milestones satisfied at its final support observation. It is not a complete task success.\n\n"
        "All episodes are in train. The task prompt is inherited from the rollout. Actions use the next measured EEF "
        "pose in the calibrated training frame and jaw in SDK units. The last action target stays inside the selected "
        "source support. All three videos use the journal's committed observation IDs. "
        "Head and lift are configured SDK constants and explicitly marked imputed.\n")
    files=[dict(path=x.relative_to(out).as_posix(),size=x.stat().st_size,sha256=sha(x)) for x in sorted(out.rglob("*")) if x.is_file()]
    write(out/"FILE_MANIFEST.json",{"files":files})
    write(out/"READY.json",{**summary,"manifest_sha256":sha(out/"FILE_MANIFEST.json"),"status":"verified_export"})
    print(json.dumps(summary),flush=True)

if __name__=="__main__":
    main()

