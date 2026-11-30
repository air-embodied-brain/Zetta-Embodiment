"""Fit small target reset translations using real multiview evidence and full recorded actions."""
from __future__ import annotations
import argparse,fcntl,json,multiprocessing,os,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault("MUJOCO_GL","egl")
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID",os.environ.get("ASTRA_RENDER_DEVICE","6"))
import mujoco,numpy as np
from modeling_agent.service.bundle import read,write,snapshot,digest,robot_contract,inventory
from modeling_agent.service.store import Store
from modeling_agent.service.pickup_backend import PickupBackend
from modeling_agent.service.initialization import translate_reset,validate_translation
from modeling_agent.refinement.evaluation import render_view
from modeling_agent.refinement.world_loss import task_loss

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--project",required=True)
    args=ap.parse_args();store=Store(ROOT/"runs/api");project=store.project(args.project)
    directory=store.root/"projects"/args.project
    directory.mkdir(parents=True,exist_ok=True)
    lock=(directory/"worker.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    backend=PickupBackend(project,directory);head=backend.initialize();source=Path(head["bundle"])
    out=directory/"initialization_search";out.mkdir(exist_ok=True)
    basecache=backend.locked.solve(source,workers=4)
    baseline={e:read(basecache/f"episode_{e:06d}.json") for e in project["spec"]["episode_ids"]}
    failed=[e for e,x in baseline.items() if not x["success_proxy"]]
    offsets=[(x,y,0.) for x,y in [(-.004,0),(.004,0),(0,-.004),(0,.004),
        (-.002,0),(.002,0),(0,-.002),(0,.002),
        (-.002,-.002),(-.002,.002),(.002,-.002),(.002,.002)]]
    env=backend.locked.env_class()(root=source,image_observations=False)
    renderer,option=backend.locked.renderer_for(env)
    name="pink_labelled_target_tube";bid=env.model.body(name).id
    qadr=int(env.model.jnt_qposadr[env.model.body_jntadr[bid]])
    link_index=env.link_names.index(name);gid=env.model.geom("v_pink_external_band").id
    observations=Path(project["spec"]["observations"]);rows=[];jobs=[]
    try:
        for eid in failed:
            env.reset(options={"episode_id":eid});original=env.data.qpos.copy()
            with np.load(source/f"episodes/episode_{eid:06d}.npz") as z:
                state={k:z[k].copy() for k in z.files}
            available={}
            for view in ("front","left","right"):
                with np.load(observations/f"episode_{eid:06d}/{view}.npz") as z:
                    if z["valid"][0,0]:
                        available[view]=np.unpackbits(z["packed_masks"][0,0],axis=-1)[...,:320].astype(bool)
            if len(available)<2:
                rows.append({"episode":eid,"eligible":False,"reason":"fewer than two valid initial real masks"})
                continue
            world=None
            if project["spec"].get("world_observations"):
                with np.load(Path(project["spec"]["world_observations"])/f"episode_{eid:06d}.npz") as z:
                    if z["valid"][0,0]:world=z["xyz"][0,0].copy()
            def initial_score(offset):
                env.data.qpos[:]=original;env.data.qpos[qadr:qadr+3]+=offset
                mujoco.mj_forward(env.model,env.data);scores={}
                for view,real in available.items():
                    _,masks=render_view(renderer,option,env,view,[[gid]])
                    sim=masks[0];scores[view]=float((real&sim).sum()/max(1,(real|sim).sum()))
                error=None if world is None else float(np.linalg.norm(env.data.geom_xpos[gid]-world))
                return scores,error
            base_iou,base_error=initial_score(np.zeros(3))
            for offset in offsets:
                iou,error=initial_score(np.asarray(offset))
                eligible=(np.mean(list(iou.values()))>=np.mean(list(base_iou.values()))-.01
                          and all(iou[v]>=base_iou[v]-.03 for v in iou)
                          and (error is None or error<=base_error+.001))
                row={"episode":eid,"offset_m":list(offset),"initial_iou":iou,"baseline_initial_iou":base_iou,
                     "world_error_m":error,"baseline_world_error_m":base_error,"eligible":bool(eligible)}
                if eligible:
                    key=digest({"episode":eid,"offset":offset});candidate=out/"candidates"/key
                    if not candidate.exists():
                        snapshot(source,candidate,controller_source=backend.controller_source)
                        updated=translate_reset(state,qadr,link_index,offset)
                        np.savez_compressed(candidate/f"episodes/episode_{eid:06d}.npz",**updated)
                    row.update(candidate=str(candidate),physics=str(out/"screen"/key))
                    jobs.append((str(candidate),eid,row["physics"]))
                rows.append(row)
    finally:
        renderer.close();env.close()
    write(out/"initial_screen.json",{"failed_episodes":failed,"maximum_translation_m":.004,"candidates":rows})
    todo=[job for job in jobs if not (Path(job[2])/f"episode_{job[1]:06d}.json").exists()]
    print("QUALIFIED_INITIAL_CANDIDATES",len(todo),flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=6,mp_context=multiprocessing.get_context("spawn")) as pool:
            list(pool.map(backend.locked.solve_one,todo))
    selected=[]
    for eid in failed:
        passing=[]
        for row in rows:
            if row["episode"]!=eid or not row["eligible"]:continue
            physics=read(Path(row["physics"])/f"episode_{eid:06d}.json")
            row["physics_summary"]={k:physics[k] for k in ["success_proxy","max_lift_m","max_contact_penetration_m","warnings","force_limit_violations"] if k in physics}
            valid=not physics["warnings"] and not physics["force_limit_violations"]
            valid=valid and physics["max_contact_penetration_m"]<=max(.002,baseline[eid]["max_contact_penetration_m"])+.002
            if valid and task_loss(physics,lift_m=.08)<task_loss(baseline[eid],lift_m=.08)-.02:
                passing.append((task_loss(physics,lift_m=.08),-np.mean(list(row["initial_iou"].values())),row))
        if passing:selected.append(min(passing,key=lambda x:x[:2])[2])
    write(out/"screening.json",{"candidates":rows,"selected":selected,"scope":"recorded actions only; no VLA feedback used"})
    if not selected:
        write(out/"result.json",{"status":"no_promotion","reason":"no qualified reset improvement"});return
    candidate=out/"candidate";snapshot(source,candidate,controller_source=backend.controller_source)
    for row in selected:
        p=Path(f"episodes/episode_{row['episode']:06d}.npz")
        with np.load(source/p) as z:before={k:z[k].copy() for k in z.files}
        with np.load(Path(row["candidate"])/p) as z:after={k:z[k].copy() for k in z.files}
        validate_translation(before,after,qadr,link_index)
        np.savez_compressed(candidate/p,**after)
    assert robot_contract(source)==robot_contract(candidate)
    revision=digest({"base":head["revision"],"selected":selected})
    cfg=read(candidate/"runtime_config.json");cfg["scene_revision"]=revision;write(candidate/"runtime_config.json",cfg)
    write(candidate/"provenance/contact_initialization.json",{"source":head,"selected":selected,
          "maximum_translation_m":.004,"qualification":"initial multiview masks and fixed-world point uncertainty, followed by recorded action replay",
          "not_ground_truth":"bounded initial-pose hypothesis; development fitting, not VLA-selected resets"})
    before=backend.evaluate(source,out/"baseline");after=backend.evaluate(candidate,out/"full",video=True)
    gate=backend.gate(before,after,min_improvement=.0002);write(out/"gate.json",gate)
    store.event(args.project,None,"initialization_gate",{"revision":revision,"gate":gate,"selected":selected})
    if not gate["passed"]:
        write(out/"result.json",{"status":"no_promotion","gate":gate});return
    new={"revision":revision,"bundle":str(candidate),"parameters":head["parameters"],"kind":"artifact"}
    write(directory/"promotion_pending.json",{"before":head["revision"],"head":new})
    store.promote(args.project,None,head["revision"],revision,gate)
    write(directory/"head.json",new);(directory/"promotion_pending.json").unlink()
    write(directory/"scene_parameters.json",inventory(candidate))
    archive=backend.export(new,out/"scene_bundle",videos=out/"full")
    write(out/"result.json",{"status":"promoted","head":new,"gate":gate,"scene_zip":str(archive),"metrics":after})

if __name__=="__main__":main()
