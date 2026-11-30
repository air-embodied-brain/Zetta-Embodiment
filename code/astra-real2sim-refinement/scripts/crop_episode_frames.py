#!/usr/bin/env python3
import argparse, json, tarfile, shutil
from pathlib import Path

CAMERAS=("head","left_wrist","right_wrist")
def obj_lines(p):
    return [json.loads(x) for x in p.open() if x.strip()]
def ts(d):
    for k in ("host_monotonic_ns","timestamp_monotonic_ns","monotonic_ns","timestamp_ns"):
        if isinstance(d.get(k),(int,float)): return d[k]
    return None
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("source",type=Path); ap.add_argument("output",type=Path); ap.add_argument("--first",type=int,required=True); ap.add_argument("--last",type=int,required=True); a=ap.parse_args()
    s=a.source.resolve(); o=a.output.resolve(); o.mkdir(parents=True,exist_ok=True)
    # Use head-camera host timestamps as the crop interval.
    hf=obj_lines(s/"cameras/head/frames.jsonl"); start=hf[a.first]["host_monotonic_ns"]; end=hf[a.last]["host_monotonic_ns"]
    for name in ("states.jsonl","events.jsonl"):
        rows=obj_lines(s/name); keep=[r for r in rows if (ts(r) is None or start<=ts(r)<=end)]
        (o/name).write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in keep))
    m=json.loads((s/"manifest.json").read_text()); m["episode_id"]="episode000_cropped"; m["episode_ref"]="rollout-PutPenInBox/episode000_cropped"; m["recording_start_monotonic_ns"]=start; m["recording_end_monotonic_ns"]=end; m["duration_s"]=(end-start)/1e9; m["crop"]={"source":str(s),"first_frame":a.first,"last_frame":a.last,"source_frame_count":len(hf)}
    m["counts"]["states"]=sum(1 for _ in (o/"states.jsonl").open()); m["counts"]["commands"]=sum(1 for _ in (o/"events.jsonl").open())
    (o/"manifest.json").write_text(json.dumps(m,indent=2)+"\n")
    for cam in CAMERAS:
        sd=s/"cameras"/cam; od=o/"cameras"/cam; od.mkdir(parents=True,exist_ok=True)
        rows=obj_lines(sd/"frames.jsonl"); selected=[r for r in rows if a.first<=r.get("index",-1)<=a.last]
        # Repack only selected RGB/depth members into one compact tar.
        outtar=od/"frames-00000.tar"; seq=[]
        with tarfile.open(outtar,"w") as tout:
            handles={}
            for r in selected:
                src_tar=s/r["rgb_archive"]; 
                if src_tar not in handles: handles[src_tar]=tarfile.open(src_tar)
                for key in ("rgb_member","depth_member"):
                    ti=handles[src_tar].getmember(r[key]); f=handles[src_tar].extractfile(ti); data=f.read(); ti.name=key.split("_")[0]+"/"+f"{r['index']-a.first:08d}.png"; ti.size=len(data); tout.addfile(ti,__import__('io').BytesIO(data))
                nr=dict(r); nr["index"]=r["index"]-a.first; nr["rgb_archive"]="cameras/%s/frames-00000.tar"%cam; nr["depth_archive"]=nr["rgb_archive"]; nr["rgb_member"]=f"rgb/{nr['index']:08d}.png"; nr["depth_member"]=f"depth/{nr['index']:08d}.png"; seq.append(nr)
            for h in handles.values(): h.close()
        (od/"frames.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in seq))
    for p in (s/"can").glob("*.bin"):
        (o/"can").mkdir(exist_ok=True); shutil.copy2(p,o/"can"/p.name)
    print(json.dumps({"output":str(o),"first":a.first,"last":a.last,"start_ns":start,"end_ns":end,"duration_s":(end-start)/1e9}))
if __name__=="__main__": main()
