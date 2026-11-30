"""Screen coupled object hypotheses with full action replay; gate finalists on all views."""
from __future__ import annotations
import argparse,json,os,sys,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from modeling_agent.service.bundle import read,write,digest,inventory
from modeling_agent.service.store import Store
from modeling_agent.service.pickup_backend import PickupBackend
from modeling_agent.refinement.world_loss import task_loss

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project",required=True)
    ap.add_argument("--finalists",type=int,default=3)
    ap.add_argument("--grid",choices=["coarse","fine","geometry"],default="coarse")
    ap.add_argument("--workers",type=int,default=4)
    args=ap.parse_args()
    if not 1 <= args.workers <= 16:raise ValueError("workers must be between 1 and 16")
    store=Store(ROOT/"runs/api");project=store.project(args.project)
    directory=store.root/"projects"/project["id"];directory.mkdir(parents=True,exist_ok=True)
    lock=(directory/"worker.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    backend=PickupBackend(project,directory)
    head=backend.initialize();out=directory/"coupled_search";out.mkdir(exist_ok=True)
    baseline_cache=backend.locked.solve(Path(head["bundle"]),workers=args.workers)
    def metrics(cache):
        rows=[read(cache/f"episode_{eid:06d}.json") for eid in project["spec"]["episode_ids"]]
        return dict(successes=sum(bool(x["success_proxy"]) for x in rows),
                    task_loss=sum(task_loss(x,lift_m=.08) for x in rows)/len(rows),
                    warnings=sum(bool(x["warnings"] or x["force_limit_violations"]) for x in rows),
                    penetration=[x["max_contact_penetration_m"] for x in rows])
    base=metrics(baseline_cache)
    candidates=[]
    if args.grid=="geometry":
        for radius in (.94,.97,1.03,1.06):
            for friction in (.65,.7,.75):
                candidates.append({**head["parameters"],"pink_radius_scale":radius,"pink_friction":friction})
    elif args.grid=="fine":
        for friction in (.65,.675,.7,.725,.75):
            for mass in (.95,1.,1.05):
                candidates.append({**head["parameters"],"pink_friction":friction,"pink_mass_scale":mass})
        for radius in (.995,1.005):
            candidates.append({**head["parameters"],"pink_radius_scale":radius})
    else:
        for friction in (.6,.7,.8):
            for mass in (.8,1.,1.2):
                candidates.append({**head["parameters"],"pink_friction":friction,"pink_mass_scale":mass})
        for friction in (.6,.7):
            for radius in (.99,1.01):
                candidates.append({**head["parameters"],"pink_friction":friction,"pink_radius_scale":radius})
    rows=[]
    for params in candidates:
        key=digest(params);path=out/f"screen_{key}.json"
        if path.exists():
            result=read(path)
        else:
            candidate=backend.candidate(params);cache=backend.locked.solve(candidate,workers=args.workers)
            result={"candidate":key,"bundle":str(candidate),"parameters":params,**metrics(cache)}
            result["eligible"]=(result["successes"]>=base["successes"] and not result["warnings"]
                and all(y<=max(.002,x)+.002 for x,y in zip(base["penetration"],result["penetration"])))
            write(path,result);store.event(project["id"],None,"physics_screen",result)
        rows.append(result);print(json.dumps(result),flush=True)
    write(out/"screening.json",{"baseline":base,"candidates":rows,"scope":"all21 full actions; no promotion from screening"})
    finalists=sorted([x for x in rows if x["eligible"] and x["parameters"]!=head["parameters"]],
                     key=lambda x:(-x["successes"],x["task_loss"]))[:args.finalists]
    before=backend.evaluate(head["bundle"],out/"baseline")
    gates=[]
    for index,item in enumerate(finalists):
        path=out/f"finalist_{index:02d}"
        after=backend.evaluate(item["bundle"],path)
        gate=backend.gate(before,after,min_improvement=.0002)
        write(path/"gate.json",gate);gates.append({"candidate":item,"gate":gate,"evaluation":after})
        store.event(project["id"],None,"candidate_gate",{"candidate":item["candidate"],"gate":gate,"evaluation":str(path/"evaluation.json")})
    passed=[x for x in gates if x["gate"]["passed"]]
    if not passed:
        write(out/"result.json",{"status":"no_promotion","gates":[{"revision":x["candidate"]["candidate"],"gate":x["gate"]} for x in gates]})
        return
    selected=min(passed,key=lambda x:x["evaluation"]["mean_loss"]);item=selected["candidate"]
    new_head={"revision":item["candidate"],"parameters":item["parameters"],"bundle":item["bundle"]}
    write(directory/"promotion_pending.json",{"before":head["revision"],"head":new_head})
    store.promote(project["id"],None,head["revision"],new_head["revision"],selected["gate"])
    write(directory/"head.json",new_head);(directory/"promotion_pending.json").unlink()
    write(directory/"scene_parameters.json",inventory(new_head["bundle"]))
    final=backend.evaluate(new_head["bundle"],out/"final",video=True)
    archive=backend.export(new_head,out/"scene_bundle",videos=out/"final")
    write(out/"result.json",{"status":"promoted","head":new_head,"gate":selected["gate"],"metrics":final,"scene_zip":str(archive)})

if __name__=="__main__":
    main()
