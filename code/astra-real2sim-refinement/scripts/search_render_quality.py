"""Screen native renderer quality settings, preserving physics and robot assets."""
from __future__ import annotations
import argparse,fcntl,sys
from pathlib import Path
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from modeling_agent.service.bundle import read,write,snapshot,inventory
from modeling_agent.service.artifacts import stage_artifact
from modeling_agent.service.store import Store
from modeling_agent.service.pickup_backend import PickupBackend

def run(project_id, store_root=None, output_directory=None, *, lock_held=False, job_id=None):
    args = argparse.Namespace(project=project_id)
    store = Store(store_root or ROOT / "runs/api")
    project = store.project(project_id)
    directory = store.root / "projects" / project_id
    directory.mkdir(parents=True, exist_ok=True)
    lock = None
    if not lock_held:
        lock = (directory / "worker.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    backend=PickupBackend(project,directory);head=backend.initialize();source=Path(head["bundle"])
    out=Path(output_directory or directory/"render_search");out.mkdir(exist_ok=True)
    baseline=backend.evaluate(source,out/"sampled_baseline",stride=30)
    rows=[]
    for samples,shadow in [(0,2048),(2,2048),(8,2048),(4,1024),(4,4096)]:
        name=f"samples_{samples}_shadow_{shadow}";candidate=directory/"artifacts"/head["revision"]/name
        if not candidate.exists():
            snapshot(source,candidate,controller_source=backend.controller_source)
            tree=ET.parse(candidate/"scene/scene.xml");quality=tree.find("visual/quality")
            quality.set("offsamples",str(samples));quality.set("shadowsize",str(shadow))
            ET.indent(tree);tree.write(candidate/"scene/scene.xml",encoding="unicode")
            write(candidate/"provenance/render_quality.json",{"offsamples":samples,"shadowsize":shadow,
                  "renderer":"MuJoCo native OpenGL","unchanged":["physics","robot materials","cameras","resolution"],
                  "rationale":"Test antialiasing and shadow resolution against real images; no policy-score selection during fitting."})
        staged,key=stage_artifact(source,candidate,directory,project["spec"]["locked_body_prefixes"])
        evaluation=backend.evaluate(staged,out/name,stride=30)
        assert baseline["physics_cache"]==evaluation["physics_cache"]
        rows.append({"name":name,"candidate":str(staged),"revision":key,"mean_loss":evaluation["mean_loss"],
                     "sampled_improvement":baseline["mean_loss"]-evaluation["mean_loss"]})
        write(out/"screening.json",{"baseline":baseline["mean_loss"],"candidates":rows,"stride":30})
        print("RENDER_SCREEN",rows[-1],flush=True)
    selected=sorted([x for x in rows if x["sampled_improvement"]>.000005],key=lambda x:x["mean_loss"])[:2]
    if not selected:
        write(out/"result.json",{"status":"no_promotion","reason":"No sampled renderer improvement"});return
    before=backend.evaluate(source,out/"baseline");passing=[];gates=[]
    for row in selected:
        path=out/(row["name"]+"_full");after=backend.evaluate(row["candidate"],path,video=True)
        assert before["physics_cache"]==after["physics_cache"]
        gate=backend.gate(before,after,min_improvement=.00002)
        write(path/"gate.json",gate);gates.append({"candidate":row["revision"],"gate":gate})
        store.event(args.project,job_id,"render_quality_gate",gates[-1])
        if gate["passed"]:passing.append((after["mean_loss"],row,gate,path,after))
    if not passing:
        write(out/"result.json",{"status":"no_promotion","gates":gates});return
    _,row,gate,path,after=min(passing,key=lambda x:x[0])
    new={"revision":row["revision"],"bundle":row["candidate"],"parameters":head["parameters"],"kind":"artifact"}
    write(directory/"promotion_pending.json",{"before":head["revision"],"head":new})
    store.promote(args.project,job_id,head["revision"],new["revision"],gate)
    write(directory/"head.json",new);(directory/"promotion_pending.json").unlink()
    write(directory/"scene_parameters.json",inventory(new["bundle"]))
    archive=backend.export(new,out/"scene_bundle",videos=path)
    write(out/"result.json",{"status":"promoted","head":new,"gate":gate,"scene_zip":str(archive),"metrics":after})
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", required=True)
    ap.add_argument("--store", type=Path, default=ROOT / "runs/api")
    args = ap.parse_args()
    run(args.project, args.store)

if __name__ == "__main__":
    main()
