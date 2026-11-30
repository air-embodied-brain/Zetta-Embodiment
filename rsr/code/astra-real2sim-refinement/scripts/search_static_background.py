"""Fit photographic static background assets and gate complete native MuJoCo replay."""
from __future__ import annotations
import argparse,fcntl,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
import cv2,numpy as np
from fit_static_background import fit_background_atlas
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
    out=Path(output_directory or directory/"background_search");out.mkdir(exist_ok=True)
    atlas=directory/"artifacts/atlas"
    fits=fit_background_atlas(backend,source,atlas)
    before_screen=backend.evaluate(source,out/"sampled_baseline",stride=30);rows=[]
    for fraction in (.25,.5,1.):
        path=directory/"artifacts"/head["revision"]/f"blend_{fraction}"
        snapshot(atlas,path,controller_source=backend.controller_source)
        for fit in fits:
            src=atlas/"scene/assets"/fit["texture_file"]
            image=cv2.imread(str(src)).astype(float)/255
            prior=np.array(fit["base_rgba"][:3])[::-1]
            image=(1-fraction)*prior+fraction*image
            cv2.imwrite(str(path/"scene/assets"/fit["texture_file"]),np.clip(np.rint(image*255),0,255).astype("uint8"))
        write(path/"provenance/background_blend.json",{"fraction":fraction,"selection":"sampled real-image loss then full21 gate"})
        staged,key=stage_artifact(source,path,directory,project["spec"]["locked_body_prefixes"])
        score=backend.evaluate(staged,out/f"sampled_{fraction}",stride=30)
        rows.append({"fraction":fraction,"candidate":str(staged),"revision":key,"mean_loss":score["mean_loss"],
                     "sampled_improvement":before_screen["mean_loss"]-score["mean_loss"]})
        write(out/"screening.json",{"baseline":before_screen["mean_loss"],"candidates":rows})
        print("BACKGROUND_SCREEN",rows[-1],flush=True)
    eligible=sorted([x for x in rows if x["sampled_improvement"]>.000005],key=lambda x:x["mean_loss"])[:2]
    if not eligible:
        write(out/"result.json",{"status":"no_promotion","reason":"No qualified sampled improvement"});return
    before=backend.evaluate(source,out/"baseline");passed=[];gates=[]
    for row in eligible:
        path=out/f"full_{row['fraction']}";after=backend.evaluate(row["candidate"],path,video=True)
        gate=backend.gate(before,after,min_improvement=.00002);write(path/"gate.json",gate)
        gates.append({"revision":row["revision"],"gate":gate});store.event(args.project,job_id,"background_gate",gates[-1])
        if gate["passed"]:passed.append((after["mean_loss"],row,gate,path,after))
    if not passed:
        write(out/"result.json",{"status":"no_promotion","gates":gates});return
    _,row,gate,path,after=min(passed,key=lambda x:x[0])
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
