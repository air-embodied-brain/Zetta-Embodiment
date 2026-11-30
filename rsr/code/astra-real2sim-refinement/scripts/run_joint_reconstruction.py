"""Joint full-episode multi-view reconstruction: one forward pass for all sampled images."""
import argparse, copy, hashlib, json, os, sys, time
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def prepare(previous,output,count):
    import pyarrow.parquet as pq
    if count < 2: raise ValueError("At least two sampled timestamps required")
    old=json.loads((previous/"manifest.json").read_text())
    manifest=copy.deepcopy(old)
    manifest.update(sample_count=count,sample_stride=None,playback_fps=5,
                    inference_mode="one joint forward per episode: all sampled timestamps and cameras",
                    ordering="time major, front / left / right",episodes=[])
    dataset=Path(old["dataset"])
    rows=pq.read_table(dataset/"meta/episodes/chunk-000/file-000.parquet").to_pylist()
    checked=set()
    for previous_ep in old["episodes"]:
        eid=previous_ep["episode_id"];meta=next(x for x in rows if x["episode_index"]==eid)
        indices=np.unique(np.linspace(0,meta["length"]-1,count).round().astype(int)).tolist()
        ep=copy.deepcopy(previous_ep)
        ep.update(frame_indices=indices,times_seconds=[i/old["source_fps"] for i in indices])
        epdir=output/f"episode_{eid:06d}";epdir.mkdir(parents=True,exist_ok=True)
        for view in old["views"]:
            source=Path(ep["videos"][view]["path"])
            if source not in checked:
                with source.open("rb") as f: assert hashlib.file_digest(f,"sha256").hexdigest()==ep["videos"][view]["sha256"]
                checked.add(source)
            cap=cv2.VideoCapture(str(source));assert cap.isOpened()
            dest=epdir/view;dest.mkdir(exist_ok=True)
            for frame in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES,ep["videos"][view]["offset_frame"]+frame)
                ok,image=cap.read()
                if not ok:raise RuntimeError(f"Cannot decode {eid}/{view}/{frame}")
                assert cv2.imwrite(str(dest/f"{frame:06d}.png"),image)
            cap.release()
        table=pq.read_table(dataset/f"data/chunk-{meta['data/chunk_index']:03d}/file-{meta['data/file_index']:03d}.parquet")
        data=table.slice(meta["dataset_from_index"],meta["length"]).to_pylist()
        assert all(x["episode_index"]==eid for x in data)
        arrays={"frame_index":indices,"timestamp":[data[i]["timestamp"] for i in indices],
                "action":[data[i]["action"] for i in indices],
                "state":[data[i]["observation.state"] for i in indices]}
        for key in ["observation.source_time","observation.receive_time"]:
            if key in table.column_names:arrays[key.replace(".","_")]=[data[i][key] for i in indices]
        np.savez_compressed(epdir/"actions.npz",**arrays)
        (epdir/"metadata.json").write_text(json.dumps(ep,indent=2))
        manifest["episodes"].append(ep)
        print("PREPARED",eid,indices,flush=True)
    output.mkdir(parents=True,exist_ok=True)
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2))

def run(a):
    from run_reconstruction_review import load_model,infer,torch
    torch.manual_seed(0);np.random.seed(0)
    torch.backends.cuda.matmul.allow_tf32=False
    model=load_model(a.model,ROOT/"models/reconstruction"/a.model)
    hook_model=model.model if a.model=="da3" else model
    forward_shapes=[]
    hook=hook_model.register_forward_pre_hook(lambda m,args:forward_shapes.append(list(args[0].shape)))
    manifest=json.loads((a.inputs/"manifest.json").read_text())
    signature=hashlib.sha256((a.inputs/"manifest.json").read_bytes()).hexdigest()
    a.output.mkdir(parents=True,exist_ok=True)
    for ep in manifest["episodes"]:
        eid=ep["episode_id"]
        if a.episodes and eid not in a.episodes:continue
        epout=a.output/f"episode_{eid:06d}";epout.mkdir(exist_ok=True)
        done=epout/"joint_summary.json"
        if done.exists():
            saved=json.loads(done.read_text())
            if saved["input_manifest_sha256"]!=signature or saved["model"]!=a.model:raise RuntimeError("Cannot reuse outputs with a different sampling manifest")
            if all((epout/f"{f:06d}.npz").exists() for f in ep["frame_indices"]):
                print("REUSE_VERIFIED_COMPLETE",a.model,eid,flush=True);continue
        paths=[a.inputs/f"episode_{eid:06d}"/v/f"{frame:06d}.png"
               for frame in ep["frame_indices"] for v in manifest["views"]]
        forward_shapes.clear()
        torch.cuda.reset_peak_memory_stats()
        started=time.monotonic()
        print("JOINT_FORWARD_START",a.model,eid,len(paths),flush=True)
        result,extra=infer(a.model,model,paths)
        torch.cuda.synchronize()
        elapsed=time.monotonic()-started
        assert len(forward_shapes)==1 and forward_shapes[0][1]==len(paths),forward_shapes
        assert result["points"].shape[0]==len(paths)
        record={"model":a.model,"episode_id":eid,"input_images":len(paths),
                "sampled_timestamps":len(ep["frame_indices"]),"frame_indices":ep["frame_indices"],
                "input_manifest_sha256":signature,"forward_calls":len(forward_shapes),
                "actual_forward_input_shapes":forward_shapes,"joint_forward_seconds":elapsed,
                "cuda_max_memory_allocated_gib":torch.cuda.max_memory_allocated()/2**30,
                "cuda_max_memory_reserved_gib":torch.cuda.max_memory_reserved()/2**30,
                "coordinate_system":"single first-front-camera gauge shared by all times; no per-frame registration",
                "world_to_front":result["raw_world_to_front"].tolist(),
                "finite_fraction":float(np.isfinite(result["points"]).all(-1).mean()),
                "interpretation":"static-scene model on dynamic images; no time token or dynamic-object tracking"}
        for i,frame in enumerate(ep["frame_indices"]):
            subset={k:(v if k=="raw_world_to_front" else v[i*3:i*3+3]) for k,v in result.items()}
            np.savez_compressed(epout/f"{frame:06d}.npz",**subset)
            state={"frame_index":frame,"seconds":frame/manifest["source_fps"],"joint_forward":True,
                   "first_image_index":i*3,"images":3,"camera_centers":subset["cameras"][:,:3,3].tolist()}
            (epout/f"{frame:06d}.json").write_text(json.dumps(state,indent=2))
        if extra:record["projection_diagnostics"]=extra
        done.write_text(json.dumps(record,indent=2))
        print("JOINT_COMPLETE",json.dumps(record),flush=True)
        del result
        torch.cuda.empty_cache()
    hook.remove()

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="command",required=True)
    prep=sub.add_parser("prepare")
    prep.add_argument("--previous",type=Path,required=True)
    prep.add_argument("--output",type=Path,required=True)
    prep.add_argument("--samples",type=int,default=16)
    runner=sub.add_parser("infer")
    runner.add_argument("--model",required=True,choices=["da3","pi3x","vggt"])
    runner.add_argument("--inputs",type=Path,required=True)
    runner.add_argument("--output",type=Path,required=True)
    runner.add_argument("--episodes",nargs="+",type=int)
    a=p.parse_args()
    if a.command=="prepare":prepare(a.previous,a.output,a.samples)
    else:run(a)

if __name__=="__main__":main()
