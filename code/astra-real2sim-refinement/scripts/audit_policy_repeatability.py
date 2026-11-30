"""Audit three retained V01 evaluations without changing any benchmark inputs."""
import argparse, hashlib, json, re, subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ["v01_task_weighted", "v10_library_api", "v01_repeat_20260921_1423"]

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(b)
    return h.hexdigest()

def cohort(v, manifest):
    rows = {}
    for entry in manifest["audits"]:
        path = ROOT / "runs/vla" / v / entry["path"]
        data = json.loads(path.read_text())
        key = (int(re.search(r"episode_(\d+)", entry["path"])[1]), data["seed"])
        assert key not in rows
        rows[key] = (path.parent, data)
    assert len(rows) == 100
    return rows

def compare_arrays(a, b):
    equal = a.shape == b.shape and np.array_equal(a, b)
    n = min(len(a), len(b))
    if n and a.shape[1:] == b.shape[1:]:
        changed = np.any(a[:n] != b[:n], axis=tuple(range(1, a.ndim))) if a.ndim > 1 else a[:n] != b[:n]
        indices = np.flatnonzero(changed)
        first = int(indices[0]) if len(indices) else (n if len(a) != len(b) else None)
        maximum = float(np.max(np.abs(a[:n].astype(float) - b[:n].astype(float))))
    else:
        first, maximum = None, None
    return dict(equal=bool(equal), shape_a=list(a.shape), shape_b=list(b.shape),
                first_changed_row=first, max_abs_difference=maximum)

def filemap(root):
    return {str(p.relative_to(root)): sha(p) for p in root.rglob("*") if p.is_file()}

def compare_maps(a, b):
    return dict(only_a=sorted(a.keys()-b.keys()), only_b=sorted(b.keys()-a.keys()),
                different=sorted(k for k in a.keys() & b.keys() if a[k] != b[k]),
                same=sum(a[k] == b[k] for k in a.keys() & b.keys()))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    out=ap.parse_args().output.resolve()
    assert out.is_relative_to(ROOT)
    out.mkdir(parents=True, exist_ok=True)
    runs={v:json.loads((ROOT/"runs/vla"/v/"run.json").read_text()) for v in VERSIONS}
    cohorts={v:cohort(v,runs[v]) for v in VERSIONS}
    results={"versions":VERSIONS, "protocol_equal": all(x["protocol"]==runs[VERSIONS[0]]["protocol"] for x in runs.values()),
             "comparisons":{}, "source_comparison":{}, "prepared_comparison":{}, "gpu_assignments":{},
             "source_manifest_validation":{}, "run_manifest_sha256":{},
             "recovered_trials":[], "current_runtime_files":{}}
    sources={v:Path(x["source"]) for v,x in runs.items()}
    for v in VERSIONS:
        results["run_manifest_sha256"][v]=sha(ROOT/"runs/vla"/v/"run.json")
        log=(ROOT/"runs/vla"/v/"rollout.log").read_text()
        results["gpu_assignments"][v]=re.findall(r"Collecting episode (\d+): GPU=(\d+), server=([^\s]+)",log)
        manifest=json.loads((sources[v]/"manifest.json").read_text())
        bad=[name for name,expected in manifest["files"].items() if sha(sources[v]/name)!=expected]
        results["source_manifest_validation"][v]={"files":len(manifest["files"]),"mismatches":bad}
        for recovery in runs[v].get("infrastructure_recovery",[]):
            for seed in recovery["seeds"]:
                audit=cohorts[v][(recovery["episode"],seed)][1]
                results["recovered_trials"].append({"version":v,"episode":recovery["episode"],"seed":seed,
                     "success":audit["success"],"reason":audit["terminal_reason"],"explanation":recovery["reason"]})
    a,b=sources[VERSIONS[0]],sources[VERSIONS[1]]
    for part in ["episodes","scene/assets","scene"]:
        results["source_comparison"][part]=compare_maps(filemap(a/part),filemap(b/part))
    for part in ["runtime_config.json","bench_env.py","load_scene.py","evaluate.py","policies.py"]:
        results["source_comparison"][part]={"sha_equal":sha(a/part)==sha(b/part)}
    archive_maps={}
    for v in VERSIONS:
        records=json.loads((ROOT/"runs/vla"/v/"model_archives.json").read_text())["models"]
        archive_maps[v]={re.search(r"episode_(\d+)",m["model"])[1]:m["sha256"] for m in records}
    results["compiled_model_sha256"]=archive_maps
    for v in VERSIONS[1:]:
        by_episode=[]
        for ep in range(10):
            ra=ROOT/"runs/vla"/VERSIONS[0]/"scenes"/f"episode_{ep:06d}"
            rb=ROOT/"runs/vla"/v/"scenes"/f"episode_{ep:06d}"
            row={"episode":ep}
            for name in ["scene.xml","task.yaml","mapping.json","reset_state.npz"]:
                row[name]={"sha_equal":sha(ra/name)==sha(rb/name)}
            ma=json.loads((ra/"metadata.json").read_text());mb=json.loads((rb/"metadata.json").read_text())
            row["metadata_differences"]={k:[ma.get(k),mb.get(k)] for k in ma.keys()|mb.keys() if ma.get(k)!=mb.get(k)}
            with np.load(ra/"reset_state.npz") as za, np.load(rb/"reset_state.npz") as zb:
                row["reset_arrays_equal"]=za.files==zb.files and all(np.array_equal(za[k],zb[k]) for k in za.files)
            by_episode.append(row)
        results["prepared_comparison"][v]=by_episode
    for va,vb in [(VERSIONS[0],VERSIONS[2]),(VERSIONS[1],VERSIONS[2])]:
        pairs=[]
        for key,(pa,aa) in sorted(cohorts[va].items()):
            pb,ab=cohorts[vb][key]
            row={"episode":key[0],"seed":key[1],"success_a":aa["success"],"success_b":ab["success"],
                 "same_initial_images":aa["initial_image_sha256"]==ab["initial_image_sha256"],
                 "same_initial_robot_state":aa["initial_state_sha256"]==ab["initial_state_sha256"],
                 "final_evaluation_equal":aa["final_evaluation"]==ab["final_evaluation"],
                 "inference_seed_a":aa["inference_seed"],"inference_seed_b":ab["inference_seed"]}
            for filename in ["raw_actions.npy","executed_actions.npy"]:
                row[filename]=compare_arrays(np.load(pa/filename),np.load(pb/filename))
            with np.load(pa/"trajectory.npz") as za,np.load(pb/"trajectory.npz") as zb:
                row["trajectory"]={k:compare_arrays(za[k],zb[k]) for k in za.files}
                row["initial_full_state_equal"]=all(np.array_equal(za[k][0],zb[k][0]) for k in ["qpos","qvel","ctrl","time"])
                for suffix,z in [("a",za),("b",zb)]:
                    row["initial_full_state_sha256_"+suffix]=hashlib.sha256(b"".join(np.asarray(z[k][0]).tobytes() for k in ["qpos","qvel","ctrl","time"])).hexdigest()
            pairs.append(row)
        results["comparisons"][va+"__"+vb]={"pairs":pairs,
            "same_full_initial_state":sum(p["initial_full_state_equal"] for p in pairs),
            "same_initial_images":sum(p["same_initial_images"] for p in pairs),
            "same_complete_raw_actions":sum(p["raw_actions.npy"]["equal"] for p in pairs),
            "same_complete_trajectory":sum(all(v["equal"] for v in p["trajectory"].values()) for p in pairs),
            "same_final_evaluation":sum(p["final_evaluation_equal"] for p in pairs),
            "outcome_changes":[p for p in pairs if p["success_a"]!=p["success_b"]]}
    results["cross_seed_initial_uniqueness"]={}
    for version in VERSIONS:
        key=VERSIONS[0]+"__"+VERSIONS[2] if version!=VERSIONS[1] else VERSIONS[1]+"__"+VERSIONS[2]
        suffix="b" if version==VERSIONS[2] else "a"
        group=[]
        for ep in range(10):
            pairs=[p for p in results["comparisons"][key]["pairs"] if p["episode"]==ep]
            images=[a["initial_image_sha256"] for (e,s),(_,a) in cohorts[version].items() if e==ep]
            group.append({"episode":ep,"unique_full_initial_states":len({p["initial_full_state_sha256_"+suffix] for p in pairs}),"unique_initial_images":len({json.dumps(x,sort_keys=True) for x in images})})
        results["cross_seed_initial_uniqueness"][version]=group
    runtime=ROOT/".runtime/agentic_embodied"
    source_runtime=Path("/opt/zetta-rsr/code/Agentic-Embodied")
    files=list((runtime/"robots/arx").glob("*.py"))+list((runtime/"robots/arx/manifests").glob("*"))+list((runtime/"scripts/deployment").glob("run_arx*.py"))
    for p in files:
        if not p.is_file():continue
        name=str(p.relative_to(runtime));original=source_runtime/name
        results["current_runtime_files"][name]={"sha256":sha(p),"mtime":p.stat().st_mtime,
             "equals_data4_current":original.exists() and sha(original)==sha(p)}
    mosaics=[]
    for ep in [3,6]:
        pa=cohorts[VERSIONS[0]][(ep,547339)][0];pb=cohorts[VERSIONS[2]][(ep,547339)][0]
        panel=Image.new("RGB",(960,750),"white");draw=ImageDraw.Draw(panel)
        for col,name in enumerate(["front_rgb","left_rgb","right_rgb"]):
            a=np.array(Image.open(pa/(name+"_frame0.png")));b=np.array(Image.open(pb/(name+"_frame0.png")))
            delta=np.abs(a.astype(np.int16)-b.astype(np.int16))
            changed=np.any(delta!=0,axis=2)
            ys,xs=np.nonzero(changed)
            d={"changed_pixels":int(changed.sum()),"total_pixels":int(changed.size),"max_abs":int(delta.max()),
               "mae":float(delta.mean()),"bbox":[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())]}
            results.setdefault("pixel_differences",{}).setdefault(str(ep),{})[name]=d
            for row,image in enumerate([a,b,np.minimum(delta*8,255).astype(np.uint8)]):
                panel.paste(Image.fromarray(image),(col*320,row*250+10))
                draw.text((col*320+4,row*250),f"ep{ep} {name} "+["original 28%","repeat 22%","abs diff x8"][row],fill="black")
        panel.save(out/f"episode_{ep:06d}_initial_difference.png")
    (out/"audit.json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps({k:v for k,v in results.items() if k in ["protocol_equal","source_comparison","recovered_trials"]}))
    for k,v in results["comparisons"].items():
        print(k,json.dumps({x:y for x,y in v.items() if x not in ["pairs","outcome_changes"]}))
    print("AUDIT_COMPLETE",flush=True)

if __name__=="__main__":main()
